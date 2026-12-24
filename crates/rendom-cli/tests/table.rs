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
