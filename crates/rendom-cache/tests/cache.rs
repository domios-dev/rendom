//! A tiny cache of ten frames, written here by hand from the description of the format.

use rendom_cache::{Blob, ColumnInfo, HEADER_START, Header, MAGIC, Reader, SCHEMA};
use rendom_core::{Digest, Kind, Name, Tick};
use std::cell::RefCell;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::rc::Rc;

fn name(text: &str) -> Name {
    Name::new(text).unwrap()
}

fn source() -> Digest {
    Digest::of(b"the scene")
}

/// Two pieces that rise by 1 m and turn by 0.1 rad around Z in each stored frame.
fn bytes(schema: &str) -> Vec<u8> {
    let mut blobs: Vec<u8> = [7_u32, 9].iter().flat_map(|id| id.to_le_bytes()).collect();
    let mut frames = Vec::new();
    let fixed_blob = Blob {
        offset: 0,
        sha256: Digest::of(&blobs),
    };
    for frame in 0..10 {
        let height = frame as f32;
        let (sin, cos) = (height * 0.05).sin_cos();
        let places = [[0.0, 0.0, height], [5.0, 0.0, height]];
        let turns = [[0.0, 0.0, sin, cos]; 2];
        let mut blob: Vec<u8> = places
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        blob.extend(turns.iter().flatten().flat_map(|x: &f32| x.to_le_bytes()));
        blob.extend([frame as u32; 2].iter().flat_map(|x| x.to_le_bytes()));
        frames.push(Blob {
            offset: blobs.len() as u64,
            sha256: Digest::of(&blob),
        });
        blobs.extend(blob);
    }
    let column = |text, kind| ColumnInfo {
        name: name(text),
        kind,
    };
    let header = Header {
        schema: schema.into(),
        object: name("rubble"),
        source: source(),
        maker: "test 1".into(),
        first: Tick(4000),
        step: Tick(2000),
        rows: 2,
        fixed: vec![column("id", Kind::U32)],
        moving: vec![
            column("place", Kind::Vec3),
            column("turn", Kind::Turn),
            column("hits", Kind::U32),
        ],
        fixed_blob,
        frames,
    };
    let header = serde_json::to_vec(&header).unwrap();
    let mut file = MAGIC.to_vec();
    file.extend((header.len() as u64).to_le_bytes());
    file.extend(Digest::of(&header).0);
    file.extend(header);
    file.extend(blobs);
    file
}

fn open(bytes: Vec<u8>) -> Result<Reader<Cursor<Vec<u8>>>, String> {
    Reader::open(Cursor::new(bytes), source()).map_err(|e| e.code)
}

/// A file that remembers which bytes were read.
struct Watched(Cursor<Vec<u8>>, Rc<RefCell<Vec<std::ops::Range<u64>>>>);

impl Read for Watched {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let at = self.0.position();
        let count = self.0.read(buffer)?;
        self.1.borrow_mut().push(at..at + count as u64);
        Ok(count)
    }
}

impl Seek for Watched {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(to)
    }
}

const FRAME_BYTES: u64 = 2 * (12 + 16 + 4);

#[test]
fn frame_7_is_read_without_the_others() {
    let file = bytes(SCHEMA);
    let blobs = file.len() as u64 - 10 * FRAME_BYTES;
    let seen = Rc::new(RefCell::new(Vec::new()));
    let mut reader = Reader::open(Watched(Cursor::new(file), seen.clone()), source()).unwrap();
    let table = reader.stored(7).unwrap();
    assert_eq!(
        table.vec3s("place").unwrap(),
        [[0.0, 0.0, 7.0], [5.0, 0.0, 7.0]]
    );
    let frame = |i: u64| blobs + i * FRAME_BYTES..blobs + (i + 1) * FRAME_BYTES;
    for range in seen.borrow().iter().filter(|range| !range.is_empty()) {
        let head = range.end <= blobs - 8;
        let seven = range.start >= frame(7).start && range.end <= frame(7).end;
        assert!(head || seven, "read {range:?}");
    }
    assert_eq!(reader.fixed().unwrap().u32s("id").unwrap(), [7, 9]);
}

#[test]
fn between_two_frames_places_go_straight_and_turns_turn() {
    let mut reader = open(bytes(SCHEMA)).unwrap();
    let table = reader.at(Tick(4000 + 7 * 2000 + 500)).unwrap();
    assert_eq!(table.vec3s("place").unwrap()[1], [5.0, 0.0, 7.25]);
    assert_eq!(table.u32s("hits").unwrap(), [7, 7]);
    let turn = table.turns("turn").unwrap()[0];
    assert!(
        (2.0 * turn[2].atan2(turn[3]) - 0.725).abs() < 1e-6,
        "{turn:?}"
    );

    let height =
        |reader: &mut Reader<_>, tick| reader.at(Tick(tick)).unwrap().vec3s("place").unwrap()[0][2];
    assert_eq!(height(&mut reader, 18_000), 7.0);
    assert_eq!(height(&mut reader, 0), 0.0);
    assert_eq!(height(&mut reader, 1_000_000), 9.0);
    assert_eq!(reader.at(Tick(18_000)).unwrap(), reader.stored(7).unwrap());
    assert_eq!(reader.stored(10).unwrap_err().code, "cache.no_frame");
}

#[test]
fn damage_and_age_are_noticed() {
    let good = bytes(SCHEMA);
    let flip = |at: usize| {
        let mut bytes = good.clone();
        bytes[at] ^= 1;
        bytes
    };
    for at in [0, 9, 20, HEADER_START as usize + 30] {
        assert_eq!(open(flip(at)).unwrap_err(), "cache.damaged", "byte {at}");
    }
    // One wrong bit in the last frame: the others can still be used.
    let mut reader = open(flip(good.len() - 1)).unwrap();
    assert!(reader.stored(7).is_ok());
    assert_eq!(reader.stored(9).unwrap_err().code, "cache.damaged");
    // Cut off in the middle of the last frame, or in the header.
    let mut reader = open(good[..good.len() - 10].to_vec()).unwrap();
    assert_eq!(reader.stored(9).unwrap_err().code, "cache.damaged");
    assert_eq!(open(good[..100].to_vec()).unwrap_err(), "cache.damaged");

    let other = Reader::open(Cursor::new(good.clone()), Digest::of(b"changed scene"));
    assert_eq!(other.unwrap_err().code, "cache.outdated");
    assert_eq!(open(bytes("rendom.cache/2")).unwrap_err(), "cache.schema");
}

#[test]
fn another_content_has_another_identity() {
    let one = open(bytes(SCHEMA)).unwrap().identity();
    let mut file = bytes(SCHEMA);
    let at = file.windows(6).position(|w| w == b"test 1").unwrap();
    file[at + 5] = b'2';
    let end = HEADER_START as usize + u64::from_le_bytes(file[8..16].try_into().unwrap()) as usize;
    let digest = Digest::of(&file[HEADER_START as usize..end]);
    file[16..48].copy_from_slice(&digest.0);
    assert_ne!(open(file).unwrap().identity(), one);
}
