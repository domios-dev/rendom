//! CPU-only integration tests for `rendom table show|filter|set|convert`.

use rendom_core::{Column, Digest, Table};
use rendom_scene::{Scene, TABLE_BIN_SCHEMA, TABLE_SCHEMA, TableFile, TableMaker};
use rendom_store::{MutateOptions, NoopHook, SceneStore};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tempfile::TempDir;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

struct RunOut {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_rendom(args: &[&str]) -> RunOut {
    let out = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("run rendom");
    RunOut {
        code: out.status.code().expect("exit code"),
        stdout: String::from_utf8(out.stdout).expect("utf8 stdout"),
        stderr: String::from_utf8(out.stderr).expect("utf8 stderr"),
    }
}

fn parse_env(out: &RunOut) -> Value {
    serde_json::from_str(out.stdout.trim()).unwrap_or_else(|e| {
        panic!(
            "invalid JSON envelope (exit {}): {e}\nstdout: {}\nstderr: {}",
            out.code, out.stdout, out.stderr
        )
    })
}

fn make_25_piece_table() -> TableFile {
    let n = 25usize;
    let ids: Vec<u32> = (0..n as u32).collect();
    let places: Vec<[f32; 3]> = (0..n).map(|i| [i as f32, 0.0, (i as f32) * 0.5]).collect();
    let sizes: Vec<[f32; 3]> = vec![[0.5, 0.5, 0.5]; n];
    let turns: Vec<[f32; 4]> = vec![[0.0, 0.0, 0.0, 1.0]; n];
    let colours: Vec<[f32; 3]> = vec![[1.0, 1.0, 1.0]; n];
    let groups: Vec<u32> = (0..n).map(|i| if i < 10 { 1 } else { 2 }).collect();
    let table = Table::default()
        .with("id", Column::U32(ids))
        .with("rest_place", Column::Vec3(places))
        .with("full_size", Column::Vec3(sizes))
        .with("rest_turn", Column::Turn(turns))
        .with("colour", Column::Vec3(colours))
        .with("group", Column::U32(groups));
    TableFile {
        schema: TABLE_SCHEMA.to_owned(),
        maker: TableMaker {
            script: "make_test.py".to_owned(),
            parameters: BTreeMap::from([("count".to_owned(), json!(n))]),
            digest: Digest::of(b"make_test.py:25"),
        },
        columns: table,
        shapes: Vec::new(),
    }
}

fn setup_external_scene(dir: &Path, use_rtab: bool) -> (PathBuf, PathBuf) {
    std::fs::create_dir_all(dir.join("tables")).unwrap();
    for f in ["time.json", "field.slang", "grey_stone.slang"] {
        std::fs::copy(format!("{FIXTURE}/{f}"), dir.join(f)).unwrap();
    }
    let tf = make_25_piece_table();
    let (rel, digest, table_path) = if use_rtab {
        let raw = tf.to_rtab_bytes().unwrap();
        let d = Digest::of(&raw);
        let rel = format!("tables/wall.{}.rtab", &d.to_string()[..8]);
        let p = dir.join(&rel);
        tf.write_rtab(&p).unwrap();
        (rel, d, p)
    } else {
        let raw = serde_json::to_vec(&tf).unwrap();
        let d = Digest::of(&raw);
        let rel = format!("tables/wall.{}.json", &d.to_string()[..8]);
        let p = dir.join(&rel);
        std::fs::write(&p, &raw).unwrap();
        (rel, d, p)
    };

    let mut val: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{FIXTURE}/scene.json")).unwrap())
            .unwrap();
    let wall = val["objects"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|o| o["name"] == "wall")
        .unwrap();
    wall["build"]["table"] = json!({"file": rel, "digest": digest.to_string()});
    wall["build"]["operators"] = json!([]);
    let scene_path = dir.join("beat.scene.json");
    std::fs::write(&scene_path, serde_json::to_string_pretty(&val).unwrap()).unwrap();
    (scene_path, table_path)
}

#[test]
fn table_show_and_filter_work_on_rtab_and_json() {
    let tmp = TempDir::new().unwrap();
    let (scene_path, table_path) = setup_external_scene(tmp.path(), true);

    // `show` via --scene + --object
    let out = run_rendom(&[
        "table",
        "show",
        "--scene",
        scene_path.to_str().unwrap(),
        "--object",
        "wall",
        "--columns",
        "id,rest_place,group",
        "--offset",
        "2",
        "--limit",
        "3",
    ]);
    assert_eq!(out.code, 0, "stderr: {}", out.stderr);
    let env = parse_env(&out);
    assert_eq!(env["ok"], true);
    assert_eq!(env["data"]["format"], "rtab");
    assert_eq!(env["data"]["rows_total"], 25);
    assert_eq!(env["data"]["shown"], 3);
    assert_eq!(env["data"]["rows"][0]["id"], 2);
    assert_eq!(env["data"]["rows"][2]["id"], 4);
    assert!(env["data"]["text"].as_str().unwrap().contains("rest_place"));

    // `show` directly via --file
    let out_f = run_rendom(&[
        "table",
        "show",
        "--file",
        table_path.to_str().unwrap(),
        "--ids",
        "0,24",
    ]);
    assert_eq!(out_f.code, 0);
    let env_f = parse_env(&out_f);
    assert_eq!(env_f["data"]["shown"], 2);
    assert_eq!(env_f["data"]["rows"][1]["id"], 24);

    // `filter` with two AND-combined predicates (component + scalar)
    let out_flt = run_rendom(&[
        "table",
        "filter",
        "--scene",
        scene_path.to_str().unwrap(),
        "--object",
        "wall",
        "--where",
        "group == 1",
        "--where",
        "rest_place.z >= 2.5",
    ]);
    assert_eq!(out_flt.code, 0, "stderr: {}", out_flt.stderr);
    let env_flt = parse_env(&out_flt);
    assert_eq!(env_flt["ok"], true);
    // Rows with group==1 are 0..10; z = i*0.5 >= 2.5 -> i in 5..10 -> 5 rows.
    assert_eq!(env_flt["data"]["matched"], 5);
    assert_eq!(env_flt["data"]["rows"][0]["id"], 5);
    assert_eq!(env_flt["data"]["rows"][4]["id"], 9);
}

#[test]
fn table_set_changes_ten_rows_as_one_revision_with_one_undo_via_rendom_store() {
    let tmp = TempDir::new().unwrap();
    let (scene_path, orig_table_path) = setup_external_scene(tmp.path(), true);
    let orig_scene = Scene::load_file(&scene_path).unwrap();

    // Dry run touches nothing.
    let dry = run_rendom(&[
        "table",
        "set",
        "--scene",
        scene_path.to_str().unwrap(),
        "--object",
        "wall",
        "--where",
        "group == 1",
        "--set",
        "rest_place.z+=1.25",
        "--set",
        "colour=[0.2,0.4,0.6]",
        "--by",
        "hollerith",
        "--dry-run",
    ]);
    assert_eq!(dry.code, 0, "stderr: {}", dry.stderr);
    let dry_env = parse_env(&dry);
    assert_eq!(dry_env["data"]["dry_run"], true);
    assert_eq!(dry_env["data"]["rows_changed"], 10);
    assert_eq!(Scene::load_file(&scene_path).unwrap(), orig_scene);

    // Real run: changes 10 rows (group == 1: ids 0..10) in ONE revision.
    let res = run_rendom(&[
        "table",
        "set",
        "--scene",
        scene_path.to_str().unwrap(),
        "--object",
        "wall",
        "--where",
        "group == 1",
        "--set",
        "rest_place.z+=1.25",
        "--set",
        "colour=[0.2,0.4,0.6]",
        "--by",
        "hollerith",
    ]);
    assert_eq!(res.code, 0, "stderr: {}", res.stderr);
    let env = parse_env(&res);
    assert_eq!(env["ok"], true);
    assert_eq!(env["data"]["rows_changed"], 10);
    assert_eq!(env["data"]["changed_ids"].as_array().unwrap().len(), 10);
    let rev = env["data"]["revision"].as_u64().unwrap();
    assert!(rev >= 2, "expected committed revision >= 2, got {rev}");

    // Old .rtab file is untouched on disk; new .rtab file exists.
    assert!(orig_table_path.exists());
    let new_rel = env["data"]["file"].as_str().unwrap();
    assert!(new_rel.ends_with(".rtab"));
    assert!(tmp.path().join(new_rel).exists());

    // Scene now loads with the 10 modified rows and 15 unchanged rows.
    let edited = Scene::load_file(&scene_path).unwrap();
    let (edited_tbl, _) = edited.object("wall").unwrap().pieces().unwrap();
    let (orig_tbl, _) = orig_scene.object("wall").unwrap().pieces().unwrap();
    let ep = edited_tbl.vec3s("rest_place").unwrap();
    let op = orig_tbl.vec3s("rest_place").unwrap();
    let ec = edited_tbl.vec3s("colour").unwrap();
    for i in 0..10 {
        assert!((ep[i][2] - (op[i][2] + 1.25)).abs() < 1e-5);
        assert_eq!(ec[i], [0.2, 0.4, 0.6]);
    }
    for i in 10..25 {
        assert_eq!(ep[i], op[i]);
        assert_eq!(ec[i], [1.0, 1.0, 1.0]);
    }

    // ONE undo through rendom-store restores the exact original scene & 10 rows!
    let store = SceneStore::open(&scene_path).by("hollerith");
    store
        .undo(None, &MutateOptions::default(), &NoopHook)
        .unwrap();
    let restored = Scene::load_file(&scene_path).unwrap();
    assert_eq!(restored, orig_scene);

    // Invalid edit (non-unit quaternion) is refused without writing.
    let bad = run_rendom(&[
        "table",
        "set",
        "--scene",
        scene_path.to_str().unwrap(),
        "--object",
        "wall",
        "--ids",
        "0",
        "--set",
        "rest_turn=[2,0,0,0]",
    ]);
    assert_ne!(bad.code, 0);
    let bad_env = parse_env(&bad);
    assert_eq!(bad_env["ok"], false);
    assert_eq!(bad_env["error"]["code"], "attribute.no_turn");
    assert_eq!(Scene::load_file(&scene_path).unwrap(), orig_scene);
}

#[test]
fn table_convert_converts_whole_film_folder_without_touching_old_files() {
    let tmp = TempDir::new().unwrap();
    let src = tmp.path().join("film_json");
    let dst = tmp.path().join("film_rtab");
    std::fs::create_dir_all(&src).unwrap();
    let (scene_src, table_src) = setup_external_scene(&src, false);

    // Add a second scene in the same folder referencing the same table, plus an unreferenced json table.
    let scene2_src = src.join("beat2.scene.json");
    std::fs::copy(&scene_src, &scene2_src).unwrap();
    let extra_tf = make_25_piece_table();
    let extra_src = src.join("tables/extra.11223344.json");
    std::fs::write(&extra_src, serde_json::to_vec(&extra_tf).unwrap()).unwrap();

    // Snapshot every source file before convert.
    let snap = |dir: &Path| -> BTreeMap<PathBuf, Vec<u8>> {
        let mut map = BTreeMap::new();
        for p in [
            dir.join("beat.scene.json"),
            dir.join("beat2.scene.json"),
            table_src.clone(),
            extra_src.clone(),
            dir.join("time.json"),
        ] {
            map.insert(p.clone(), std::fs::read(&p).unwrap());
        }
        map
    };
    let before_snap = snap(&src);

    // Dry run creates nothing.
    let dry = run_rendom(&[
        "table",
        "convert",
        "--dir",
        src.to_str().unwrap(),
        "--out",
        dst.to_str().unwrap(),
        "--dry-run",
    ]);
    assert_eq!(dry.code, 0, "stderr: {}", dry.stderr);
    assert!(!dst.exists());

    // Real convert of the whole film folder into --out.
    let out = run_rendom(&[
        "table",
        "convert",
        "--dir",
        src.to_str().unwrap(),
        "--out",
        dst.to_str().unwrap(),
    ]);
    assert_eq!(out.code, 0, "stderr: {}", out.stderr);
    let env = parse_env(&out);
    assert_eq!(env["ok"], true);
    assert_eq!(env["data"]["scenes"].as_array().unwrap().len(), 2);
    assert!(env["data"]["bytes_after"].as_u64().unwrap() > 0);
    assert!(env["data"]["bytes_before"].as_u64().unwrap() > 0);

    // Source folder is completely untouched (zero old files changed, zero new files added).
    assert_eq!(snap(&src), before_snap);
    let src_tables: Vec<_> = std::fs::read_dir(src.join("tables"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(src_tables.len(), 2, "source tables dir must not gain or lose files");

    // Converted folder loads bit-for-bit identically to the original JSON folder.
    let s1_old = Scene::load_file(&scene_src).unwrap();
    let s1_new = Scene::load_file(dst.join("beat.scene.json")).unwrap();
    assert_eq!(s1_new, s1_old);
    let s2_new = Scene::load_file(dst.join("beat2.scene.json")).unwrap();
    assert_eq!(s2_new, s1_old);

    // Verify converted table file is genuine .rtab (rendom.table/2).
    let rtab_files: Vec<PathBuf> = std::fs::read_dir(dst.join("tables"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(rtab_files.len(), 2);
    for p in &rtab_files {
        assert_eq!(p.extension().and_then(|s| s.to_str()), Some("rtab"));
        let tf = TableFile::read_file(p).unwrap();
        assert_eq!(tf.schema, TABLE_BIN_SCHEMA);
    }

    // Refuses --out equal to --dir.
    let same = run_rendom(&[
        "table",
        "convert",
        "--dir",
        src.to_str().unwrap(),
        "--out",
        src.to_str().unwrap(),
    ]);
    assert_eq!(same.code, 2);
}

#[test]
fn damaged_rtab_file_is_refused_with_file_and_next_step_by_cli() {
    let tmp = TempDir::new().unwrap();
    let (_, table_path) = setup_external_scene(tmp.path(), true);
    let raw = std::fs::read(&table_path).unwrap();
    let cut_path = tmp.path().join("short.rtab");
    std::fs::write(&cut_path, &raw[..raw.len() - 7]).unwrap();

    let out = run_rendom(&["table", "show", "--file", cut_path.to_str().unwrap()]);
    assert_ne!(out.code, 0);
    let env = parse_env(&out);
    assert_eq!(env["ok"], false);
    assert_eq!(env["error"]["code"], "table.damaged");
    assert!(
        env["error"]["file"]
            .as_str()
            .expect("error.file")
            .ends_with("short.rtab"),
        "env={env}"
    );
    assert!(!env["error"]["next"].as_str().unwrap().is_empty());
}

/// The command that `table.stale` names works, shows first what it will do, and leaves the scene
/// alone if the script fails; the clean-up removes only with `--yes`.
#[test]
fn make_and_clean() {
    let folder = TempDir::new().unwrap();
    let scene = folder.path().join("scene.json");
    let script = |cut: &str| {
        let text = format!(
            "def table(size, seed):\n    w, d, h = size\n    return {{'id': ('u32', [1, 2]), \
             'rest_place': ('vec3', [(-w / 4, 0, 0), (w / 4, 0, 0)]), 'full_size': ('vec3', [(w / {cut}, d, h)] * 2)}}\n"
        );
        std::fs::write(folder.path().join("stones.py"), text).unwrap();
    };
    script("2");
    let text = json!({
        "schema": "rendom.scene/1", "name": "a", "frame": [16, 9], "seed": 1,
        "objects": [{"name": "wall", "class": "wall", "size": [4, 1, 2], "at": [0, 0, 1],
                     "build": {"kind": "pieces", "table": {"made_by": {"script": "stones.py", "with": {"seed": 1}}}}}],
        "shots": [{"name": "s", "from": 0, "to": 1, "camera": {"pos": [0, -9, 2], "target": [0, 0, 1], "vfov": 30}}]
    });
    SceneStore::create(&scene, text, &NoopHook).unwrap();
    let path = scene.to_str().unwrap();
    let make = |more: &[&str]| {
        let out = run_rendom(&[&["table", "make", "wall", "--scene", path], more].concat());
        (out.code, parse_env(&out))
    };
    let tables = || std::fs::read_dir(folder.path().join("tables")).map_or(0, Iterator::count);

    let (code, dry) = make(&["--dry-run"]);
    assert_eq!((code, tables()), (0, 0));
    assert_eq!(dry["data"]["commands"][0][3], "stones.py");
    assert_eq!(dry["data"]["tables"][0]["code"], "table.stale");
    let (code, made) = make(&[]);
    assert_eq!((code, &made["data"]["revision"], tables()), (0, &json!(2), 1), "{made}");
    let (code, again) = make(&[]);
    assert_eq!((code, &again["data"]["tables"], &again["data"]["revision"]), (0, &json!([]), &json!(2)));

    let before = std::fs::read(&scene).unwrap();
    script("0");
    let (code, failed) = make(&[]);
    assert_eq!((code, &failed["error"]["code"]), (5, &json!("table.maker_failed")));
    assert_eq!((std::fs::read(&scene).unwrap(), tables()), (before, 1));

    let alone = folder.path().join("tables/wall.0123abcd.rtab");
    std::fs::write(&alone, "old").unwrap();
    let file = std::fs::File::options().write(true).open(&alone).unwrap();
    file.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(3600)).unwrap();
    drop(file);
    let clean = |more: &[&str]| parse_env(&run_rendom(&[&["table", "clean", "--scene", path], more].concat()));
    let shown = clean(&[]);
    assert_eq!((&shown["data"]["old_bytes"], &shown["data"]["removed"]), (&json!(3), &json!(false)));
    assert!(alone.exists());
    assert_eq!(clean(&["--yes"])["data"]["old"][0]["file"], "tables/wall.0123abcd.rtab");
    assert_eq!((alone.exists(), tables()), (false, 1));
}

#[test]
fn table_make_and_builtin_work_with_preset_looks() {
    let folder = TempDir::new().unwrap();
    let scene_path = folder.path().join("scene.json");
    let path = scene_path.to_str().unwrap();

    let new = run_rendom(&["scene", "new", "--name", "preset_wall", "--scene", path, "--by", "anna"]);
    assert_eq!(new.code, 0, "{}", new.stdout);
    let set = run_rendom(&[
        "scene",
        "set",
        "looks.slate",
        r#"{"preset":"wet_slate"}"#,
        "--scene",
        path,
        "--by",
        "anna",
    ]);
    assert_eq!(set.code, 0, "{}", set.stdout);

    // 1. Built-in wall table make succeeds when the scene uses a preset look.
    let built = run_rendom(&[
        "table",
        "make",
        "keep",
        "--builtin",
        "wall",
        "class=tower",
        "size=[10,10,18]",
        "on=ground",
        "look=slate",
        "with.thick=1.2",
        "with.teeth=1.2",
        "--scene",
        path,
        "--by",
        "anna",
    ]);
    assert_eq!(built.code, 0, "table make --builtin failed with preset: {}", built.stdout);
    let built_env = parse_env(&built);
    assert_eq!(built_env["ok"], true);
    assert_eq!(built_env["data"]["files"].as_array().unwrap().len(), 1);

    // 2. Plain `table make` rebuild after a size change also unfolds presets cleanly.
    let resize = run_rendom(&["scene", "set", "keep.size.z", "20", "--scene", path, "--by", "anna"]);
    assert_eq!(resize.code, 0, "{}", resize.stdout);
    let rebuilt = run_rendom(&["table", "make", "keep", "--scene", path, "--by", "anna"]);
    assert_eq!(rebuilt.code, 0, "table make rebuild failed with preset: {}", rebuilt.stdout);
    let rebuilt_env = parse_env(&rebuilt);
    assert_eq!(rebuilt_env["ok"], true);
    assert_eq!(rebuilt_env["data"]["files"].as_array().unwrap().len(), 1);

    // 3. The written scene still preserves `"preset": "wet_slate"` verbatim.
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    assert_eq!(saved["looks"]["slate"]["preset"], "wet_slate");
}

/// A film with a wall, for the makers that work on what stands there. Answers the exit code and the envelope.
fn with_a_wall(folder: &TempDir) -> impl Fn(&[&str]) -> (i32, Value) {
    let scene = folder.path().join("scene.json").to_str().unwrap().to_owned();
    let run = move |words: &[&str]| {
        let out = run_rendom(&[words, &["--scene", &scene, "--by", "anna"]].concat());
        (out.code, parse_env(&out))
    };
    let (code, new) = run(&["scene", "new", "--name", "broken"]);
    assert_eq!(code, 0, "{new}");
    let size = ["class=wall", "size=[4,0.5,3]", "on=ground", "with.stone=0.8", "with.course=0.5"];
    let (code, made) = run(&[&["table", "make", "keep", "--builtin", "wall"], &size[..]].concat());
    assert_eq!(code, 0, "{made}");
    run
}

fn object_of(folder: &TempDir, name: &str) -> Value {
    let text = std::fs::read_to_string(folder.path().join("scene.json")).unwrap();
    let scene: Value = serde_json::from_str(&text).unwrap();
    scene["objects"].as_array().unwrap().iter().find(|one| one["name"] == name).unwrap().clone()
}

fn with_table(folder: &TempDir, name: &str) -> (Value, Table) {
    let object = object_of(folder, name);
    let file = object["build"]["table"]["file"].as_str().unwrap();
    let table = TableFile::read_file(&folder.path().join(file)).unwrap().columns;
    (object, table)
}

/// `scene motion add NAME break` cuts the stones near the blow, keeps the others, and adds the two motions.
#[test]
fn a_blow_breaks_a_wall_by_one_command() {
    let folder = TempDir::new().unwrap();
    let run = with_a_wall(&folder);
    let before = object_of(&folder, "keep");
    let words = ["scene", "motion", "add", "keep", "break", "at=0.5", "from=[0,-1,0]", "reach=0.7", "grain=0.12"];
    let (code, dry) = run(&[&words[..], &["--dry-run"]].concat());
    assert_eq!((code, &dry["data"]["dry_run"]), (0, &json!(true)), "{dry}");
    assert_eq!(object_of(&folder, "keep"), before, "a dry run changes nothing");
    let (code, done) = run(&words);
    assert_eq!(code, 0, "{done}");
    let (object, after) = with_table(&folder, "keep");
    let nodes: Vec<&str> = object["build"]["operators"].as_array().unwrap().iter().filter_map(|node| node["operator"].as_str()).collect();
    assert_eq!(nodes, ["shatter", "fall"]);
    let parts = after.u32s("part").unwrap().iter().filter(|part| **part != 0).count();
    assert_eq!(done["data"]["parts"], parts);
    let broken = done["data"]["broken"].as_u64().unwrap() as usize;
    // the shapes of the parts lie in the table file; the scene stays short
    assert!(object["build"].get("shapes").is_none(), "{object}");
    let file = object["build"]["table"]["file"].as_str().unwrap().to_owned();
    let shapes = TableFile::read_file(folder.path().join(&file)).unwrap().shapes;
    assert_eq!(shapes.len(), parts);
    let scene_file = folder.path().join("scene.json");
    let shown = run_rendom(&["table", "show", "--scene", scene_file.to_str().unwrap(), "--object", "keep", "--json"]);
    let told = &parse_env(&shown)["data"]["shapes"];
    assert_eq!((&told["count"], &told["in"]), (&json!(parts), &json!("table file")), "{told}");
    // every stone stays there whole until it is struck
    let stones = done["data"]["stones"].as_u64().unwrap() as usize;
    assert!(broken > 0 && broken < stones, "{broken} of {stones}");
    assert_eq!(after.rows(), stones + parts);

    let (code, again) = run(&["table", "break", "keep"]);
    assert_eq!((code, &again["error"]["code"]), (6, &json!("fracture.already")), "{again}");
    let (code, wrong) = run(&["scene", "motion", "add", "keep", "break", "at=1", "grian=0.2"]);
    assert_ne!(code, 0);
    assert!(wrong["error"]["next"].as_str().unwrap().contains("grain"), "{wrong}");
    // one step back gives the wall as it was
    assert_eq!(run(&["scene", "undo"]).0, 0);
    assert_eq!(object_of(&folder, "keep"), before);
    let (code, nobody) = run(&["table", "break", "keep", "--ids", "99999"]);
    assert_eq!((code, &nobody["error"]["code"]), (6, &json!("fracture.no_hit")), "{nobody}");

    // broken once more: a changed row takes the shapes along into the next file
    assert_eq!(run(&words).0, 0);
    let file = |object: &Value| object["build"]["table"]["file"].as_str().unwrap().to_owned();
    let before = file(&object_of(&folder, "keep"));
    let (code, set) = run(&["table", "set", "--object", "keep", "--rows", "0", "--set", "tumble=[0,0,1]"]);
    assert_eq!(code, 0, "{set}");
    let after = file(&object_of(&folder, "keep"));
    assert_ne!(after, before);
    assert_eq!(TableFile::read_file(folder.path().join(&after)).unwrap().shapes, shapes);
}

/// `table apart` turns copies into the pieces they are made of, in the same places.
#[test]
fn a_copy_comes_apart_by_one_command() {
    let folder = TempDir::new().unwrap();
    let file = folder.path().join("scene.json");
    let run = |words: &[&str]| {
        let out = run_rendom(&[words, &["--scene", file.to_str().unwrap(), "--by", "anna"]].concat());
        (out.code, parse_env(&out))
    };
    let thing = |name: &str, size: [f32; 3], at: [f32; 3]| {
        json!({"name": name, "class": "tower", "size_reason": "a test", "size": size, "at": at, "look": "stone"})
    };
    let mut towers = thing("towers", [9.0, 1.0, 4.0], [40.0, 40.0, 2.0]);
    towers["yaw"] = json!(30);
    towers["build"] = json!({"kind": "copies", "of": ["tower"], "table": {"id": {"u32": [5, 6]}, "rest_place": {"vec3": [[-4, 0, -2], [4, 0, -2]]},
        "scale": {"f32": [1, 0.5]}, "lean": {"vec3": [[0, 0, 0], [0.1, 0, 0]]}}});
    // the top is a wedge, which goes along into the pieces
    let wedge = rendom_parts::STONES.iter().find(|stone| stone.name == "wedge").unwrap();
    let mut top = thing("top", [1.0, 1.0, 2.0], [0.0, 0.0, 3.0]);
    top["build"] = json!({"kind": "pieces", "shapes": [wedge.shape(&Default::default()).unwrap()],
        "table": {"id": {"u32": [1]}, "rest_place": {"vec3": [[0, 0, 0]]}, "full_size": {"vec3": [[1, 1, 2]]}, "shape": {"u32": [1]}}});
    let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3,
        "models": {"tower": [thing("foot", [1.0, 1.0, 2.0], [0.0, 0.0, 1.0]), top]},
        "objects": [thing("keep", [4.0, 4.0, 9.0], [0.0, 0.0, 4.5]), towers],
        "looks": {"stone": {"kind": "material.slate"}},
        "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -9, 1], "target": [0, 0, 1], "vfov": 38}]}]});
    std::fs::write(&file, scene.to_string()).unwrap();
    std::fs::write(folder.path().join("time.json"), r#"{"rate": [24, 1], "end": 48000, "strikes": {}}"#).unwrap();

    let (code, leans) = run(&["table", "apart", "towers", "--at", "0.5"]);
    assert_eq!((code, &leans["error"]["code"]), (6, &json!("apart.leans")), "{leans}");
    let (code, wall) = run(&["table", "apart", "keep", "--at", "0.5"]);
    assert_eq!((code, &wall["error"]["code"]), (6, &json!("apart.no_copies")), "{wall}");
    let words = ["table", "apart", "towers", "--at", "0.5", "--ids", "5"];
    let (code, dry) = run(&[&words[..], &["--dry-run"]].concat());
    assert_eq!((code, &dry["data"]["pieces"]), (0, &json!(2)), "{dry}");
    let (code, done) = run(&words);
    assert_eq!(code, 0, "{done}");
    assert_eq!(done["data"]["objects"], json!(["towers_apart_1", "towers_apart_2"]));

    // two words that only the layout knows
    let mut plain: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    for object in plain["objects"].as_array_mut().unwrap() {
        object.as_object_mut().unwrap().retain(|key, _| key != "hangs" && key != "into");
    }
    let solved = folder.path().join("plain.json");
    std::fs::write(&solved, plain.to_string()).unwrap();
    let scene = Scene::load_file(&solved).unwrap();
    let at = |name: &str, tick| {
        let now = scene.object(name).unwrap().pieces_at(&Default::default(), rendom_core::Tick(tick)).unwrap();
        now.iter().flatten().map(|now| now.size[2] > 0.0).collect::<Vec<_>>()
    };
    assert_eq!([at("towers", 23_999), at("towers", 24_000)], [[true, true], [false, true]]);
    assert_eq!([at("towers_apart_2", 23_999), at("towers_apart_2", 24_000)], [[false], [true]]);
    let shapes = |name: &str| scene.object(name).unwrap().shapes().1.len();
    assert_eq!((shapes("towers_apart_1"), shapes("towers_apart_2")), (0, 1));
    // the top of the first tower stands where it stood in the copy
    let place = scene.object("towers_apart_2").unwrap().pieces().unwrap().0.vec3s("rest_place").unwrap()[0];
    let (sin, cos) = 30_f32.to_radians().sin_cos();
    let wanted = [40.0 - 4.0 * cos, 40.0 - 4.0 * sin, 3.0];
    assert!((0..3).all(|i| (place[i] - wanted[i]).abs() < 1e-4), "{place:?} {wanted:?}");
    let (code, again) = run(&words);
    assert_eq!((code, &again["error"]["code"]), (6, &json!("apart.already")), "{again}");
}

#[test]
fn pebbles_lie_on_a_wall_by_one_command() {
    let folder = TempDir::new().unwrap();
    let run = with_a_wall(&folder);
    let words = ["table", "make", "snow", "--builtin", "scatter", "with.on=keep", "with.dense=60", "with.grain=0.05", "with.up=0.7"];
    let (code, made) = run(&words);
    assert_eq!(code, 0, "{made}");
    let (object, table) = with_table(&folder, "snow");
    // on the top of a wall of 3 m, about 60 on each of its 2 square metres; ledges between the stones may hold some more
    let up = object["at"][2].as_f64().unwrap() as f32;
    let high = table.vec3s("rest_place").unwrap().iter().filter(|place| (up + place[2] - 3.0).abs() < 0.12).count();
    assert!((60..=130).contains(&high), "{high} of {}", table.rows());
    assert_eq!(object["into"], json!(["keep"]));
    let more = ["table", "make", "leaves", "--builtin", "scatter", "with.on=keep", "with.up=0.7", "into=[\"snow\"]"];
    let (code, made) = run(&more);
    assert_eq!(code, 0, "{made}");
    assert_eq!(object_of(&folder, "leaves")["into"], json!(["snow", "keep"]));
    let (code, wrong) = run(&["table", "make", "ash", "--builtin", "scatter", "with.on=kep"]);
    assert_ne!(code, 0);
    assert!(wrong["error"].to_string().contains("keep"), "{wrong}");
}
