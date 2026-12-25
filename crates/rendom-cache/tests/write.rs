//! What the writer writes, the reader reads; and half a file never has the name of a whole one.

use rendom_cache::{About, Reader, Writer};
use rendom_core::math::UPRIGHT;
use rendom_core::{Column, Digest, Name, Table, Tick};
use std::fs::File;

fn about() -> About {
    About {
        object: Name::new("pile").unwrap(),
        source: Digest::of(b"stones"),
        maker: "test".into(),
        first: Tick(0),
        step: Tick(1000),
    }
}

fn frame(height: f32) -> Table {
    Table::default()
        .with(
            "place",
            Column::Vec3(vec![[0.0, 0.0, height], [1.0, 0.0, height]]),
        )
        .with("turn", Column::Turn(vec![UPRIGHT; 2]))
}

fn ids() -> Table {
    Table::default().with("id", Column::U32(vec![4, 9]))
}

fn written(heights: &[f32]) -> Writer {
    let mut writer = Writer::new(about(), &ids()).unwrap();
    heights
        .iter()
        .for_each(|h| writer.frame(&frame(*h)).unwrap());
    writer
}

#[test]
fn what_is_written_is_read_and_the_same_frames_give_the_same_bytes() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("deep/pile.bake");
    let identity = written(&[5.0, 3.0, 0.5]).write(&path).unwrap();
    let mut reader = Reader::open(File::open(&path).unwrap(), about().source).unwrap();
    assert_eq!(reader.identity(), identity);
    assert_eq!(reader.fixed().unwrap(), ids());
    assert_eq!(reader.stored(1).unwrap(), frame(3.0));
    assert_eq!(reader.at(Tick(500)).unwrap(), frame(4.0));
    assert_eq!(
        written(&[5.0, 3.0, 0.5]).bytes().unwrap().0,
        std::fs::read(&path).unwrap()
    );
    let names: Vec<_> = std::fs::read_dir(path.parent().unwrap()).unwrap().collect();
    assert_eq!(names.len(), 1, "nothing half is left");
}

#[test]
fn a_pile_at_rest_takes_no_room() {
    let short = written(&[1.0, 0.0]).bytes().unwrap().0.len();
    let long = written(&[&[1.0][..], &[0.0; 50]].concat())
        .bytes()
        .unwrap()
        .0;
    // only the header names each frame
    assert!(
        long.len() - short < 49 * 120,
        "{} bytes more",
        long.len() - short
    );
    let mut reader = Reader::open(std::io::Cursor::new(long), about().source).unwrap();
    assert_eq!(reader.stored(50).unwrap(), frame(0.0));
}

#[test]
fn a_cut_file_is_refused() {
    let (bytes, _) = written(&[1.0, 0.0]).bytes().unwrap();
    let open = |bytes: &[u8]| Reader::open(std::io::Cursor::new(bytes.to_vec()), about().source);
    let cut = open(&bytes[..bytes.len() - 1])
        .unwrap()
        .stored(1)
        .unwrap_err();
    assert_eq!(cut.code, "cache.damaged");
    assert_eq!(open(&bytes[..60]).unwrap_err().code, "cache.damaged");
}

#[test]
fn wrong_tables_are_refused_before_they_are_written() {
    let code = |e: rendom_core::Error| e.code;
    let none = Writer::new(about(), &Table::default()).unwrap_err();
    assert_eq!(code(none), "cache.no_id");
    let still = About {
        step: Tick(0),
        ..about()
    };
    assert_eq!(code(Writer::new(still, &ids()).unwrap_err()), "cache.step");
    assert_eq!(code(written(&[]).bytes().unwrap_err()), "cache.no_frames");
    let mut writer = written(&[1.0]);
    for (table, expected) in [
        (
            Table::default().with("place", Column::Vec3(vec![[0.0; 3]; 2])),
            "cache.other_columns",
        ),
        (
            frame(1.0).with("turn", Column::Turn(vec![[0.0; 4]; 2])),
            "cache.no_turn",
        ),
        (
            frame(1.0).with("place", Column::Vec3(vec![[0.0; 3]])),
            "cache.rows",
        ),
    ] {
        assert_eq!(code(writer.frame(&table).unwrap_err()), expected);
    }
    let twice = written(&[]).frame(&ids()).unwrap_err();
    assert_eq!(code(twice), "cache.column_twice");
}
