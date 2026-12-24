//! Tables of attributes, the camera and digests.

use rendom_core::math::{Vec3, add, dot, normalize, scale, sub};
use rendom_core::{Camera, Column, Digest, Error, Kind, Name, Table};

fn good() -> Table {
    Table::default()
        .with("id", Column::U32(vec![7, 3]))
        .with("rest_place", Column::Vec3(vec![[0.0; 3], [1.0; 3]]))
        .with("full_size", Column::Vec3(vec![[0.4; 3]; 2]))
        .with("arrive", Column::I32(vec![-500, 0]))
        .with("film_wear", Column::F32(vec![0.1, 0.2]))
}

#[test]
fn a_table_is_packed_and_mistakes_are_all_named() {
    let object = Name::new("tower").unwrap().object_id();
    let pieces = good().pieces(object).unwrap();
    assert_eq!(
        (pieces[0].id, pieces[1].id, pieces[0].object),
        (7, 3, object.0)
    );
    assert_ne!(pieces[0].pattern_offset, pieces[1].pattern_offset);

    let codes = |table: Table| -> Vec<String> {
        table
            .check_pieces()
            .into_iter()
            .map(|e: Error| e.code)
            .collect()
    };
    assert_eq!(codes(good()), Vec::<String>::new());
    assert_eq!(
        codes(good().with("arrive", Column::I32(vec![0, -500]))),
        ["attribute.order"]
    );
    assert_eq!(
        codes(good().with("id", Column::U32(vec![3, 3]))),
        ["attribute.id_twice"]
    );
    assert_eq!(
        codes(good().with("seed", Column::F32(vec![1.0, 2.0]))),
        ["attribute.kind"]
    );
    assert_eq!(
        codes(good().with("place", Column::Vec3(vec![[0.0; 3]; 2]))),
        ["attribute.reserved"]
    );
    assert_eq!(
        codes(good().with("film_wear", Column::F32(vec![f32::NAN, 0.0]))),
        ["attribute.not_a_number"]
    );
    let several = good()
        .with("full_size", Column::Vec3(vec![[0.4, 0.0, 0.4]; 2]))
        .with("film_wear", Column::F32(vec![0.0]));
    assert_eq!(codes(several), ["attribute.length", "attribute.no_size"]);
}

#[test]
fn a_table_survives_text_and_bytes() {
    let text = serde_json::to_string(&good()).unwrap();
    assert_eq!(serde_json::from_str::<Table>(&text).unwrap(), good());
    let column = Column::Turn(vec![[0.0, 0.0, 0.6, 0.8]]);
    assert_eq!(
        Column::from_bytes(Kind::Turn, column.bytes()),
        Some(column.clone())
    );
    assert_eq!(Column::from_bytes(Kind::Turn, &column.bytes()[1..]), None);
}

#[test]
fn points_have_their_own_record() {
    let table = Table::default()
        .with("id", Column::U32(vec![1]))
        .with("rest_place", Column::Vec3(vec![[1.0, 2.0, 3.0]]))
        .with("rest_radius", Column::F32(vec![0.002]));
    let points = table
        .points(Name::new("dust").unwrap().object_id())
        .unwrap();
    assert_eq!(
        (points[0].rest_place, points[0].radius),
        ([1.0, 2.0, 3.0], 0.002)
    );
}

#[test]
fn the_camera_sees_x_right_and_z_up_looking_along_y() {
    let camera = Camera {
        pos: [0.0, -10.0, 2.0],
        target: [0.0, 0.0, 2.0],
        vfov: 90.0,
        focus: 10.0,
        aperture: 0.0,
        shift: [0.0; 2],
    };
    let axes: [Vec3; 3] = camera.axes();
    assert_eq!(axes, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let aspect = 1080.0 / 1920.0;
    for screen in [[0.5, 0.5], [0.9, 0.1], [0.0, 1.0]] {
        let place = add(camera.pos, scale(camera.direction(screen, aspect), 7.0));
        let (back, _) = camera.screen(place, aspect).unwrap();
        assert!((back[0] - screen[0]).abs() < 1e-5 && (back[1] - screen[1]).abs() < 1e-5);
    }
    let (right_and_high, depth) = camera.screen([1.0, 0.0, 3.0], aspect).unwrap();
    assert!(right_and_high[0] > 0.5 && right_and_high[1] < 0.5 && (depth - 10.0).abs() < 1e-5);
    assert_eq!(camera.screen([0.0, -20.0, 2.0], aspect), None);
    assert!((camera.pixel_size(10.0, 1000) - 0.02).abs() < 1e-7);
}

#[test]
fn a_shifted_picture_slides_and_does_not_turn() {
    let straight = Camera {
        pos: [3.0, -10.0, 2.0],
        target: [0.0, 0.0, 4.0],
        vfov: 40.0,
        focus: 10.0,
        aperture: 0.0,
        shift: [0.0; 2],
    };
    let shifted = Camera {
        shift: [0.1, 0.25],
        ..straight
    };
    assert_eq!(shifted.axes(), straight.axes());
    let aspect = 1080.0 / 1920.0;
    for place in [[0.0, 0.0, 4.0], [1.0, 5.0, 9.0], [2.0, -3.0, 0.0]] {
        let (before, depth) = straight.screen(place, aspect).unwrap();
        let (after, same_depth) = shifted.screen(place, aspect).unwrap();
        // A quarter of the height more above: everything moves down by it, and to the left by a
        // tenth of the height, which is a larger share of the narrow width.
        assert!((after[0] - (before[0] - 0.1 / aspect)).abs() < 1e-5);
        assert!((after[1] - (before[1] + 0.25)).abs() < 1e-5);
        assert_eq!(depth, same_depth);
        // `direction` and `screen` say the same, and `frame` is what `direction` is made of.
        let way = shifted.direction(after, aspect);
        let straight_way = sub(place, shifted.pos);
        let off = sub(way, normalize(straight_way));
        assert!(dot(off, off).sqrt() < 1e-5);
    }
    let [right, middle, up] = shifted.frame(aspect);
    let corner = normalize(add(middle, add(right, up)));
    assert_eq!(shifted.direction([1.0, 0.0], aspect), corner);
    assert!((dot(middle, shifted.axes()[1]) - 1.0).abs() < 1e-6);
    // A scene that does not speak of it has none.
    let written = r#"{"pos": [0, 0, 0], "target": [0, 1, 0], "vfov": 30}"#;
    let read: Camera = serde_json::from_str(written).unwrap();
    assert_eq!(read.shift, [0.0; 2]);
}

#[test]
fn a_digest_counts_borders_between_parts() {
    let empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    assert_eq!(Digest::of(b"").to_string(), empty);
    assert_eq!(Digest::try_from(empty.to_owned()).unwrap(), Digest::of(b""));
    assert!(Digest::try_from("zz".to_owned()).is_err());
    let ab: [(&str, &[u8]); 2] = [("x", b"a"), ("y", b"bc")];
    let cd: [(&str, &[u8]); 2] = [("x", b"ab"), ("y", b"c")];
    assert_ne!(Digest::of_parts(ab), Digest::of_parts(cd));
}
