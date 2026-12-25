//! Tests for the binary column table format (`.rtab`, schema `rendom.table/2`).

use rendom_core::math::turn_around;
use rendom_core::{Column, Digest, Name, Shape, Table, Whole};
use rendom_scene::{
    Build, Scene, TABLE_ALIGN, TABLE_BIN_SCHEMA, TABLE_HEADER_START, TABLE_MAGIC, TABLE_SCHEMA,
    TableFile, TableHeader, TableMaker,
};
use std::collections::BTreeMap;

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

fn sample_maker() -> TableMaker {
    TableMaker {
        script: "make_sample.py".to_owned(),
        parameters: BTreeMap::from([
            ("seed".to_owned(), serde_json::json!(42)),
            ("count".to_owned(), serde_json::json!(4)),
        ]),
        digest: Digest::of(b"make_sample.py:seed=42,count=4"),
    }
}

fn sample_all_kinds() -> TableFile {
    let q0 = turn_around([0.0, 0.0, 1.0], 0.25);
    let q1 = turn_around([0.0, 1.0, 0.0], -0.4);
    let q2 = turn_around([1.0, 0.0, 0.0], 0.7);
    let q3 = [0.0, 0.0, 0.0, 1.0];
    let table = Table::default()
        .with("id", Column::U32(vec![10, 20, 30, 40]))
        .with("arrive", Column::I32(vec![-48_000, -24_000, -12_000, 0]))
        .with("lift", Column::F32(vec![1.5, 2.25, 3.75, 0.0]))
        .with(
            "rest_place",
            Column::Vec3(vec![
                [-1.0, 2.0, 0.5],
                [0.25, -0.5, 1.0],
                [3.0, 4.0, 5.0],
                [0.0, 0.0, 0.0],
            ]),
        )
        .with(
            "full_size",
            Column::Vec3(vec![
                [0.5, 0.6, 0.7],
                [0.4, 0.5, 0.6],
                [0.8, 0.9, 1.0],
                [1.0, 1.0, 1.0],
            ]),
        )
        .with(
            "extra_v4",
            Column::Vec4(vec![
                [1.0, 2.0, 3.0, 4.0],
                [-1.5, 0.0, 0.5, 2.5],
                [0.1, 0.2, 0.3, 0.4],
                [9.0, 8.0, 7.0, 6.0],
            ]),
        )
        .with("rest_turn", Column::Turn(vec![q0, q1, q2, q3]));

    TableFile {
        schema: TABLE_SCHEMA.to_owned(),
        maker: sample_maker(),
        columns: table,
        shapes: Vec::new(),
    }
}

#[test]
fn rtab_round_trip_preserves_every_kind_bit_for_bit_and_aligns_columns() {
    let tf = sample_all_kinds();
    let bytes = tf.to_rtab_bytes().unwrap();
    assert!(bytes.starts_with(TABLE_MAGIC));

    let hdr = TableFile::read_rtab_header("tables/sample.rtab", &bytes).unwrap();
    assert_eq!(hdr.schema, TABLE_BIN_SCHEMA);
    assert_eq!(hdr.rows, 4);
    assert_eq!(hdr.maker, tf.maker);
    assert_eq!(hdr.columns.len(), 7);
    for col in &hdr.columns {
        assert_eq!(col.offset % (TABLE_ALIGN as u64), 0, "unaligned {}", col.name);
    }

    let back = TableFile::read_bytes("tables/sample.rtab", &bytes).unwrap();
    assert_eq!(back.schema, TABLE_BIN_SCHEMA);
    assert_eq!(back.maker, tf.maker);
    assert_eq!(back.columns.columns.len(), tf.columns.columns.len());
    for (name, orig) in &tf.columns.columns {
        let got = back.columns.columns.get(name).expect("column present");
        assert_eq!(got.kind(), orig.kind());
        assert_eq!(got.bytes(), orig.bytes(), "bit mismatch on {name}");
    }
}

#[test]
fn rtab_zero_and_one_row_tables_round_trip_cleanly() {
    for count in [0usize, 1usize] {
        let table = Table::default()
            .with("id", Column::U32((0..count as u32).collect()))
            .with("rest_place", Column::Vec3(vec![[1.0, 2.0, 3.0]; count]))
            .with("full_size", Column::Vec3(vec![[0.5, 0.5, 0.5]; count]));
        let tf = TableFile {
            schema: TABLE_BIN_SCHEMA.to_owned(),
            maker: sample_maker(),
            columns: table,
            shapes: Vec::new(),
        };
        let bytes = tf.to_rtab_bytes().unwrap();
        let back = TableFile::read_bytes("edge.rtab", &bytes).unwrap();
        assert_eq!(back.columns, tf.columns);
    }
}

#[test]
fn scene_loads_rtab_and_json_tables_equally_and_checks_digest() {
    let scene_text = std::fs::read_to_string(format!("{FOLDER}/scene.json")).unwrap();
    let inline_scene = Scene::read("scene.json", &scene_text).unwrap();
    let wall_table = match &inline_scene.object("wall").unwrap().build {
        Build::Pieces { table, .. } => table.clone(),
        _ => unreachable!(),
    };
    let tf = TableFile {
        schema: TABLE_BIN_SCHEMA.to_owned(),
        maker: sample_maker(),
        columns: wall_table,
        shapes: Vec::new(),
    };

    // Write to a temporary directory on disk and verify Scene::load_file end-to-end.
    let tmp = std::env::temp_dir().join(format!("rendom_rtab_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("tables")).unwrap();

    let raw_rtab = tf.to_rtab_bytes().unwrap();
    let digest = Digest::of(&raw_rtab);
    let short = &digest.to_string()[..8];
    let rel = format!("tables/wall.{short}.rtab");
    let written_digest = tf.write_rtab(tmp.join(&rel)).unwrap();
    assert_eq!(written_digest, digest);

    // Copy scene shaders so Scene::load_file finds everything relative to tmp.
    for f in ["field.slang", "grey_stone.slang"] {
        std::fs::copy(format!("{FOLDER}/{f}"), tmp.join(f)).unwrap();
    }

    let mut val: serde_json::Value = serde_json::from_str(&scene_text).unwrap();
    let wall_obj = val["objects"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|o| o["name"] == "wall")
        .unwrap();
    wall_obj["build"]["table"] = serde_json::json!({
        "file": rel,
        "digest": digest.to_string(),
    });
    let rtab_scene_text = serde_json::to_string_pretty(&val).unwrap();
    std::fs::write(tmp.join("scene.json"), &rtab_scene_text).unwrap();

    // Load from disk via Scene::load_file.
    let loaded_disk = Scene::load_file(tmp.join("scene.json")).unwrap();
    assert_eq!(loaded_disk, inline_scene);

    // Load in-memory via Scene::load_bytes.
    let loaded_mem = Scene::load_bytes("scene.json", &rtab_scene_text, |p| {
        assert_eq!(p, rel);
        Ok(raw_rtab.clone())
    })
    .unwrap();
    assert_eq!(loaded_mem, inline_scene);

    // Tampered byte fails scene digest check before decoding.
    let mut bad = raw_rtab.clone();
    *bad.last_mut().unwrap() ^= 0x01;
    let err = Scene::load_bytes("scene.json", &rtab_scene_text, |_| Ok(bad.clone())).unwrap_err();
    assert_eq!(err.code, "table.digest_mismatch");
    assert_eq!(err.place.as_ref().unwrap().file, "scene.json");
    assert!(!err.next.is_empty());

    // Direct TableFile::read_file works on both .rtab and .json.
    let back_rtab = TableFile::read_file(tmp.join(&rel)).unwrap();
    assert_eq!(back_rtab.columns, tf.columns);

    let json_path = tmp.join("tables/wall.json");
    let json_tf = TableFile {
        schema: TABLE_SCHEMA.to_owned(),
        ..tf.clone()
    };
    std::fs::write(&json_path, serde_json::to_vec(&json_tf).unwrap()).unwrap();
    let back_json = TableFile::read_file(&json_path).unwrap();
    assert_eq!(back_json.columns, tf.columns);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn damaged_or_shortened_rtab_is_refused_with_file_and_next_step() {
    let tf = sample_all_kinds();
    let bytes = tf.to_rtab_bytes().unwrap();
    let hdr_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let hdr_end = TABLE_HEADER_START + hdr_len;
    let data_start = (hdr_end + TABLE_ALIGN - 1) & !(TABLE_ALIGN - 1);

    let check_refused = |label: &str, buf: &[u8], expected_code: &str| {
        let err = TableFile::read_bytes("tables/broken.rtab", buf)
            .expect_err(&format!("{label}: expected refusal"));
        assert_eq!(err.code, expected_code, "{label}: got {err:?}");
        assert_eq!(
            err.place.as_ref().map(|p| p.file.as_str()),
            Some("tables/broken.rtab"),
            "{label}: missing file place"
        );
        assert!(!err.next.is_empty(), "{label}: missing next step");
    };

    // 1. Shortened at every boundary: empty, partial magic, partial prefix, mid-header, mid-data, -1 byte.
    for cut in [
        0,
        4,
        47,
        TABLE_HEADER_START + 5,
        hdr_end.saturating_sub(1),
        data_start,
        data_start + 8,
        bytes.len() - 1,
    ] {
        check_refused(&format!("cut={cut}"), &bytes[..cut], "table.damaged");
    }

    // 2. Wrong magic.
    let mut bad_magic = bytes.clone();
    bad_magic[..8].copy_from_slice(b"BADMAGIC");
    check_refused("bad_magic", &bad_magic, "table.damaged");

    // 3. Flipped bit in header JSON.
    let mut bad_hdr = bytes.clone();
    bad_hdr[TABLE_HEADER_START + 2] ^= 0x01;
    check_refused("bad_hdr_digest", &bad_hdr, "table.damaged");

    // 4. Flipped bit in column payload (header digest still matches, column SHA-256 catches it).
    let mut bad_col = bytes.clone();
    let last = bad_col.len() - 1;
    bad_col[last] ^= 0x80;
    check_refused("bad_col_digest", &bad_col, "table.damaged");

    // 5. Trailing garbage byte.
    let mut trailing = bytes.clone();
    trailing.push(0);
    check_refused("trailing_byte", &trailing, "table.damaged");

    // 6. Non-zero header padding byte (if padding exists).
    if data_start > hdr_end {
        let mut bad_pad = bytes.clone();
        bad_pad[hdr_end] = 0xff;
        check_refused("bad_hdr_pad", &bad_pad, "table.damaged");
    }

    // 7. Unknown schema with valid header digest -> table.schema.
    let mut hdr: TableHeader = serde_json::from_slice(&bytes[TABLE_HEADER_START..hdr_end]).unwrap();
    hdr.schema = "rendom.table/99".to_owned();
    let new_hdr_bytes = serde_json::to_vec(&hdr).unwrap();
    let mut wrong_schema = Vec::new();
    wrong_schema.extend_from_slice(TABLE_MAGIC);
    wrong_schema.extend_from_slice(&(new_hdr_bytes.len() as u64).to_le_bytes());
    wrong_schema.extend_from_slice(&Digest::of(&new_hdr_bytes).0);
    wrong_schema.extend_from_slice(&new_hdr_bytes);
    check_refused("wrong_schema", &wrong_schema, "table.schema");

    // 8. Duplicate column name in crafted header -> table.damaged.
    let mut dup_hdr: TableHeader =
        serde_json::from_slice(&bytes[TABLE_HEADER_START..hdr_end]).unwrap();
    let first_col = dup_hdr.columns[0].clone();
    dup_hdr.columns.push(first_col);
    let dup_hdr_bytes = serde_json::to_vec(&dup_hdr).unwrap();
    let dup_data_start = (TABLE_HEADER_START + dup_hdr_bytes.len() + TABLE_ALIGN - 1)
        & !(TABLE_ALIGN - 1);
    let mut dup_buf = Vec::new();
    dup_buf.extend_from_slice(TABLE_MAGIC);
    dup_buf.extend_from_slice(&(dup_hdr_bytes.len() as u64).to_le_bytes());
    dup_buf.extend_from_slice(&Digest::of(&dup_hdr_bytes).0);
    dup_buf.extend_from_slice(&dup_hdr_bytes);
    dup_buf.resize(dup_data_start, 0);
    dup_buf.extend_from_slice(&bytes[data_start..]);
    check_refused("duplicate_col", &dup_buf, "table.damaged");

    // 9. Non-UTF-8 garbage with .json extension -> table.damaged (no panic).
    let err = TableFile::read_bytes("tables/junk.json", &[0xff, 0xfe, 0x00, 0x01]).unwrap_err();
    assert_eq!(err.code, "table.damaged");
    assert_eq!(err.place.as_ref().unwrap().file, "tables/junk.json");
    assert!(!err.next.is_empty());

    // 10. Writing a TableFile with mismatched column lengths or empty maker is refused.
    let mut bad_tf = sample_all_kinds();
    bad_tf
        .columns
        .columns
        .insert(Name::new("id").unwrap(), Column::U32(vec![1, 2]));
    assert_eq!(bad_tf.to_rtab_bytes().unwrap_err().code, "attribute.length");

    let mut empty_maker = sample_all_kinds();
    empty_maker.maker.script = "   ".to_owned();
    assert_eq!(empty_maker.to_rtab_bytes().unwrap_err().code, "table.maker");
}

#[test]
fn python_tools_rendom_table_writes_rtab_bit_for_bit_matching_rust() {
    let tf = sample_all_kinds();
    let rust_bytes = tf.to_rtab_bytes().unwrap();

    let tmp = std::env::temp_dir().join(format!("rendom_py_rtab_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let json_in = tmp.join("in.json");
    std::fs::write(&json_in, serde_json::to_vec(&tf).unwrap()).unwrap();
    let out_np = tmp.join("out_np.rtab");
    let out_std = tmp.join("out_std.rtab");

    let tools_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools");
    let script = r#"
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import rendom_table as rt

tf = json.load(open(sys.argv[2]))
cols = {k: next(iter(v.items())) for k, v in tf["columns"].items()}
maker = tf["maker"]

# Pure stdlib path (force _np = None)
saved = rt._np
rt._np = None
try:
    rt.write_rtab(sys.argv[3], cols, script=maker["script"], parameters=maker["parameters"], maker_digest=maker["digest"])
finally:
    rt._np = saved

# Default path (numpy if installed, else stdlib)
if rt._np is not None:
    np = rt._np
    np_cols = {k: (t, np.asarray(v, dtype=np.dtype(rt._KINDS[t][2]))) for k, (t, v) in cols.items()}
else:
    np_cols = cols
rt.write_rtab(sys.argv[4], np_cols, script=maker["script"], parameters=maker["parameters"], maker_digest=maker["digest"])
"#;

    let status = std::process::Command::new("python")
        .args([
            "-c",
            script,
            tools_dir.to_str().unwrap(),
            json_in.to_str().unwrap(),
            out_std.to_str().unwrap(),
            out_np.to_str().unwrap(),
        ])
        .status();

    let Ok(status) = status else {
        // If python is absent on a test host, skip cleanly.
        let _ = std::fs::remove_dir_all(&tmp);
        return;
    };
    assert!(status.success(), "python writer failed: {status}");

    let py_std = std::fs::read(&out_std).unwrap();
    let py_np = std::fs::read(&out_np).unwrap();
    assert_eq!(py_std, py_np, "stdlib and numpy .rtab outputs must match");
    assert_eq!(
        py_std, rust_bytes,
        "Python tools/rendom_table.py bytes must match Rust TableFile::to_rtab_bytes bit for bit"
    );

    let back = TableFile::read_file(&out_std).unwrap();
    assert_eq!(back.columns, tf.columns);
    assert_eq!(back.maker, tf.maker);

    let _ = std::fs::remove_dir_all(&tmp);
}

fn cube(half: f32) -> Shape {
    let faces = (0..6).map(|side| {
        let mut face = [0.0, 0.0, 0.0, half];
        face[side / 2] = if side % 2 == 0 { 1.0 } else { -1.0 };
        face
    });
    Shape::from_faces(faces.collect::<Vec<_>>())
}

/// Three boxes, whose shapes lie in the same file: a whole stone, a part of it, and one that says its own bevel.
fn with_shapes() -> TableFile {
    let part = Shape {
        cut: vec![1, 4],
        of: Some(Whole { shape: 1, place: [0.1, -0.0, 1.0 / 3.0], size: [2.0, 1.0, 0.7] }),
        ..cube(0.3)
    };
    let own = Shape { name: "wedge".into(), bevel: Some(0.0), chip_share: Some(0.25), ..cube(1.5) };
    TableFile {
        schema: TABLE_BIN_SCHEMA.to_owned(),
        maker: sample_maker(),
        columns: Table::default()
            .with("id", Column::U32(vec![1, 2, 3]))
            .with("rest_place", Column::Vec3(vec![[0.0; 3], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0]]))
            .with("full_size", Column::Vec3(vec![[1.0; 3]; 3]))
            .with("shape", Column::U32(vec![1, 2, 3])),
        shapes: vec![cube(0.5), part, own],
    }
}

#[test]
fn shapes_go_through_the_file_bit_for_bit() {
    let table = with_shapes();
    let bytes = table.to_rtab_bytes().unwrap();
    assert_eq!(TableFile::read_bytes("a.rtab", &bytes).unwrap(), table);
    let text = TableFile { schema: TABLE_SCHEMA.to_owned(), ..table.clone() };
    let back = TableFile::read("a.json", &serde_json::to_string(&text).unwrap()).unwrap();
    assert_eq!(back.shapes, table.shapes);
    // -0 is not 0: the text of the numbers would not show it
    assert_eq!(back.shapes[1].of.unwrap().place[1].to_bits(), (-0.0_f32).to_bits());

    // any byte that is another one is found, also among the shapes
    for at in (0..bytes.len()).step_by(7).chain(bytes.len() - 40..bytes.len()) {
        let mut wrong = bytes.clone();
        wrong[at] ^= 0x10;
        assert!(TableFile::read_bytes("a.rtab", &wrong).is_err(), "byte {at}");
    }
    for short in [1, 15, 16, 100] {
        assert!(TableFile::read_bytes("a.rtab", &bytes[..bytes.len() - short]).is_err());
    }
}

/// The digest of a table made by the program before it knew shapes.
#[test]
fn a_table_without_shapes_is_the_file_it_always_was() {
    let digest = Digest::of(&sample_all_kinds().to_rtab_bytes().unwrap()).to_string();
    assert_eq!(digest, "fd0a28b53ae1f33e2f8da48f82171a3c7df9c1a9676d87fc750ad3164e428629");
}

#[test]
fn a_scene_takes_the_shapes_of_its_table_file_and_refuses_two_lists() {
    let table = with_shapes();
    let bytes = table.to_rtab_bytes().unwrap();
    let bare = TableFile { shapes: Vec::new(), ..table.clone() }.to_rtab_bytes().unwrap();
    let scene_of = |bytes: &[u8], own: Option<&[Shape]>| {
        let mut build = serde_json::json!({"kind": "pieces", "table": {"file": "tables/a.rtab", "digest": Digest::of(bytes).to_string()}});
        if let Some(own) = own {
            build["shapes"] = serde_json::to_value(own).unwrap();
        }
        let text = serde_json::json!({"schema": "rendom.scene/1", "name": "t", "frame": [1, 1], "seed": 3,
            "objects": [{"name": "stones", "class": "free", "size_reason": "a test", "size": [9, 9, 9], "at": [0, 0, 0], "look": "grey", "build": build}],
            "looks": {"grey": {"kind": "material.plain"}},
            "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -20, 0], "target": [0, 0, 0], "vfov": 30}]}]});
        Scene::load_bytes("scene.json", &text.to_string(), |_| Ok(bytes.to_vec()))
    };
    let scene = |own: Option<&[Shape]>| scene_of(&bytes, own);
    let found = scene(None).unwrap();
    let (of, list) = found.objects[0].shapes();
    assert_eq!((of, list), (&[1, 2, 3][..], &table.shapes[..]));
    let error = scene(Some(&table.shapes)).unwrap_err();
    assert_eq!(error.code, "table.shapes_twice", "{error}");
    // the same scene as with the shapes written in it, so frames have the same identity
    assert_eq!(scene_of(&bare, Some(&table.shapes)).unwrap(), found);
    // an empty list is no list
    assert_eq!(scene(Some(&[])).unwrap(), found);
}
