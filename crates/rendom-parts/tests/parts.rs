//! Parts and repeats against scenes written out by hand, split, changes and refusals. No card.

use rendom_core::{Name, PieceRest, Strikes, When};
use rendom_layout::{InFrame, LayoutScene, SolvedLayout, probe_at, solve};
use rendom_parts::{changes, guard, split, unfold, unfold_value};
use rendom_scene::{Object, Scene};
use rendom_store::{MutateOptions, NoopHook, SceneStore};
use serde_json::{Value, json};

const TOWER: &str = r#""parts": {"tower": {
  "with": {"roof": {"unit": "m", "range": [3, 12], "default": 7, "see": "how tall the pointed roof is"}},
  "objects": [
   {"name": "wall", "class": "tower", "size": ["self", "self", "self-$roof"], "look": "slate"},
   {"name": "roof", "class": "wall", "size": ["self", "self", "$roof"], "on": "wall", "look": "tile"}]}}"#;

/// A scene on a rock, seen from the front.
fn scene(parts: &str, objects: &str, groups: &str) -> String {
    let parts = if parts.is_empty() {
        String::new()
    } else {
        format!("{parts},\n ")
    };
    format!(
        r#"{{"schema": "rendom.scene/1", "name": "castle", "frame": [1920, 1080], "seed": 11,
 {parts}"objects": [
  {{"name": "sea", "class": "stage", "size": [900, 900, 1], "at": [0, 0, -0.5]}},
  {{"name": "rock", "class": "rock", "size": [120, 80.6, 10], "on": "sea", "aside": [3, 0]}}{objects}],
 "groups": [{groups}],
 "shots": [{{"name": "wide", "from": 0, "to": 4, "camera": {{"pos": [0, -220, 60], "target": [0, 0, 20], "vfov": 40}}}}]}}"#
    )
}

fn solved(text: &str) -> SolvedLayout {
    let unfolded = unfold("scene.json", text).unwrap_or_else(|e| panic!("{e:#?}"));
    let solved = unfolded
        .solve(&Strikes::default())
        .unwrap_or_else(|e| panic!("{e:#?}"));
    let report = unfolded.check(&solved, &Strikes::default());
    assert_eq!(report.errors, [], "the check refuses it");
    solved
}

/// The code of the first mistake, and all that is said about it.
fn refusal(text: &str) -> (String, String) {
    let unfolded = unfold("scene.json", text);
    let error = unfolded
        .and_then(|u| u.solve(&Strikes::default()))
        .unwrap_err();
    (error.code.clone(), error.to_string())
}

fn value(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

/// Everything about an object but its name and number.
fn nameless(object: &Object) -> (Object, Vec<PieceRest>) {
    let mut rest = Vec::new();
    if let Some((table, _)) = object.pieces() {
        rest = table.pieces(object.id()).unwrap();
        rest.iter_mut().for_each(|piece| piece.object = 0);
    }
    let mut object = object.clone();
    object.name = Name::new("x").unwrap();
    object.build = Default::default();
    (object, rest)
}

/// The same picture: everything the renderer is given, apart from names.
fn assert_same_picture(a: &Scene, b: &Scene) {
    assert_eq!(a.objects.len(), b.objects.len());
    for (a, b) in a.objects.iter().zip(&b.objects) {
        assert_eq!(nameless(a), nameless(b), "{} and {}", a.name, b.name);
        let columns = |o: &Object| {
            let (table, motion) = o.pieces()?;
            let mut columns = table.columns;
            columns.remove(&Name::new("seed").unwrap());
            Some((columns, motion.clone()))
        };
        assert_eq!(columns(a), columns(b), "{} and {}", a.name, b.name);
    }
    assert_eq!(
        (&a.shots, &a.looks, &a.tracks),
        (&b.shots, &b.looks, &b.tracks)
    );
}

#[test]
fn three_uses_and_a_ring_are_what_a_hand_writes_out() {
    let uses = r#",
  {"name": "west_tower", "class": "tower", "size": [10, 10, 41], "on": "rock", "inside": {"left": 1, "back": 2.5}, "part": "tower"},
  {"name": "main_tower", "class": "tower", "size": [14.2, 14.2, 60.3], "on": "rock", "right_of": "west_tower", "gap": 3.1, "part": "tower", "with": {"roof": 11.5}},
  {"name": "gate", "class": "tower", "size": ["west_tower-1", 8, 30], "on": "rock", "right_of": "main_tower", "part": "tower"},
  {"name": "tower", "class": "tower", "size": [6, 6, 25], "on": "rock", "part": "tower", "repeat": {"count": 6, "around": "rock", "radius": 33.3}},
  {"name": "flag", "class": "wall", "size": [1, 1, 3], "on": "tower/3_roof"},
  {"name": "keep", "class": "tower", "size": [5, 5, 12], "on": "rock", "left_of": "tower/3", "gap": 2}"#;
    let a_tower = |name: &str, size: [f64; 2], roof: f64, place: &str| {
        let [side, tall] = size;
        format!(
            r#",
  {{"name": "{name}_wall", "class": "tower", "size": [{side}, {side}, {}], "on": "rock", {place}, "look": "slate"}},
  {{"name": "{name}_roof", "class": "wall", "size": [{side}, {side}, {roof}], "on": "{name}_wall", "look": "tile"}}"#,
            tall - roof
        )
    };
    let mut hand = a_tower(
        "west",
        [10.0, 41.0],
        7.0,
        r#""inside": {"left": 1, "back": 2.5}"#,
    );
    hand += &a_tower(
        "main",
        [14.2, 60.3],
        11.5,
        r#""right_of": "west_wall", "gap": 3.1"#,
    );
    hand += r#",
  {"name": "gate_wall", "class": "tower", "size": ["west_wall-1", 8, 23], "on": "rock", "right_of": "main_wall", "look": "slate"},
  {"name": "gate_roof", "class": "wall", "size": [9, 8, 7], "on": "gate_wall", "look": "tile"}"#;
    // The rock has its middle at 3, 0.
    for (i, degrees) in [0.0f64, 60.0, 120.0, 180.0, 240.0, 300.0]
        .iter()
        .enumerate()
    {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let y = if i % 3 == 0 { 0.0 } else { 33.3 * sin };
        let place = format!(r#""at": [{}, {y}]"#, 3.0 + 33.3 * cos);
        hand += &a_tower(&format!("t{}", i + 1), [6.0, 25.0], 7.0, &place);
    }
    hand += r#",
  {"name": "flag", "class": "wall", "size": [1, 1, 3], "on": "t3_roof"},
  {"name": "keep", "class": "tower", "size": [5, 5, 12], "on": "rock", "left_of": "t3_wall", "gap": 2}"#;

    // Towers of the ring go through those of the row here; only places count in this test.
    let made = unfold("scene.json", &scene(TOWER, uses, "")).unwrap();
    let made = made.solve(&Strikes::default()).unwrap().scene;
    let hand = LayoutScene::read("hand.json", &scene("", &hand, "")).unwrap();
    let hand = solve(&hand, &Strikes::default()).unwrap().scene;
    assert_same_places(&made, &hand);
}

/// Places and sizes agree to the bit; the seeds hang on the names and may differ.
fn assert_same_places(a: &Scene, b: &Scene) {
    assert_eq!(a.objects.len(), b.objects.len());
    for (a, b) in a.objects.iter().zip(&b.objects) {
        assert_eq!(nameless(a).0, nameless(b).0, "{} and {}", a.name, b.name);
        let bits = |o: &Object| o.at.map(f32::to_bits);
        assert_eq!(
            bits(a),
            bits(b),
            "{} at {:?} and {} at {:?}",
            a.name,
            a.at,
            b.name,
            b.at
        );
    }
}

const RING: &str = r#",
  {"name": "tower", "class": "tower", "size": [6, 6, 25], "on": "rock", "part": "tower", "repeat": {"count": 6, "around": "rock", "radius": 30}}"#;

#[test]
fn a_ring_has_its_names_and_each_can_be_spoken_of() {
    let beside = r#",
  {"name": "hut", "class": "hall", "size": [10, 6, 6], "on": "rock", "right_of": "tower/3_wall", "gap": 1},
  {"name": "shed", "class": "hall", "size": [10, 6, "tower/2-18"], "on": "rock", "align": {"x": "tower/5"}, "front_of": "tower/5"}"#;
    let text = scene(TOWER, &format!("{RING}{beside}"), "");
    let text = text.replace(
        r#"{"pos": [0, -220, 60], "target": [0, 0, 20], "vfov": 40}"#,
        r#"{"eye_z": 40, "vfov": 40, "want": {"tower/3": {"height": 20, "x": 40}}}"#,
    );
    let solved = solved(&text);
    let mut names = vec!["tower".to_owned()];
    for i in 1..=6 {
        names.extend([
            format!("tower/{i}"),
            format!("tower/{i}_wall"),
            format!("tower/{i}_roof"),
        ]);
    }
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let start = When::tick(rendom_core::Tick(0));
    let probes = probe_at(&solved, &Strikes::default(), &start, None, None, &names).unwrap();
    for name in names {
        let probe = &probes[&Name::new(name).unwrap()];
        assert_ne!(probe.in_frame, InFrame::Unknown, "{name}");
    }
    assert_eq!(
        solved.scene.object("hut").unwrap().at[0],
        3.0 - 15.0 + 3.0 + 1.0 + 5.0
    );
    assert_eq!(solved.scene.object("shed").unwrap().size[2], 7.0);
    let (code, _) = refusal(&scene(
        TOWER,
        &format!(r#"{RING}, {{"name": "x", "size": [1, 1, 1], "on": "tower/3/wall"}}"#),
        "",
    ));
    assert_eq!(code, "scene.invalid_value");
}

/// A part with something off its middle, a member that leans on another by its side only, and one
/// that goes by the edge of the whole.
const HOUSE: &str = r#""parts": {"house": {"objects": [
   {"name": "hall", "class": "hall", "size": ["self-6", "self", "self"], "inside": {"left": 0}},
   {"name": "annex", "class": "wall", "size": [6, 8, 6], "right_of": "hall", "inside": {"back": 1}},
   {"name": "lamp", "class": "free", "size_reason": "a lamp", "size": [1, 1, 1], "on": "annex", "align": {"right": "self"}}]}}"#;

#[test]
fn a_box_with_things_off_its_middle_stands_as_one() {
    let house = |place: &str| {
        format!(
            r#", {{"name": "house", "class": "hall", "size": [20, 12, 10], "part": "house", {place}}}"#
        )
    };
    let at = |place: &str| {
        let solved = solved(&scene(HOUSE, &house(place), ""));
        ["house/hall", "house/annex", "house/lamp"]
            .map(|name| solved.scene.object(name).unwrap().at)
    };
    // Seen from the middle of the box: hall at -3, 0; annex at 7, 1; lamp at 9.5, 1.
    let around = |x: f32, y: f32| {
        [
            [x - 3.0, y, 15.0],
            [x + 7.0, y + 1.0, 13.0],
            [x + 9.5, y + 1.0, 16.5],
        ]
    };
    assert_eq!(at(r#""on": "rock""#), around(3.0, 0.0));
    assert_eq!(
        at(r#""on": "rock", "inside": {"left": 2, "front": 1}"#),
        around(-45.0, -33.3)
    );
    assert_eq!(
        at(r#""on": "rock", "inside": {"right": 2, "back": 1}"#),
        around(51.0, 33.3)
    );
    assert_eq!(at(r#""at": [5, 6, 15]"#), around(5.0, 6.0));
    assert_eq!(at(r#""on": "rock", "aside": [1, 2]"#), around(4.0, 2.0));
    // A quarter turn: what was right is behind.
    let turned = at(r#""on": "rock", "yaw": 90"#);
    assert_eq!(
        turned,
        [[3.0, -3.0, 15.0], [2.0, 7.0, 13.0], [2.0, 9.5, 16.5]]
    );
}

#[test]
fn a_row_is_placed_as_a_whole() {
    let row = |place: &str, repeat: &str| {
        let objects = format!(
            r#", {{"name": "post", "class": "wall", "size": [2, 1, 3], "on": "rock", {place} "repeat": {repeat}}}"#
        );
        let solved = solved(&scene("", &objects, ""));
        [1, 2, 3].map(|i| solved.scene.object(&format!("post/{i}")).unwrap().at)
    };
    let x = r#"{"count": 3, "along": "x", "gap": 4}"#;
    assert_eq!(
        row("", x),
        [[-3.0, 0.0, 11.5], [3.0, 0.0, 11.5], [9.0, 0.0, 11.5]]
    );
    assert_eq!(row(r#""inside": {"right": 0},"#, x)[2][0], 62.0);
    assert_eq!(row(r#""inside": {"left": 0},"#, x)[0][0], -56.0);
    let y = r#"{"count": 3, "along": "y", "gap": 1}"#;
    assert_eq!(row("", y).map(|at| at[1]), [-2.0, 0.0, 2.0]);
}

/// Two stones that fly in, so that places at rest and at the start can be compared.
const WALL: &str = r#""class": "wall", "size": [4, 1, 2], "build": {"kind": "pieces",
   "table": {"id": {"u32": [1, 2]}, "rest_place": {"vec3": [[-1, 0, 0], [1, 0, 0]]}, "full_size": {"vec3": [[2, 1, 2], [2, 1, 2]]},
    "start_place": {"vec3": [[-9, 3, 5], [8, 1, 4]]}, "spin": {"vec3": [[1, 0, 0], [0, 1, 0]]}, "lift": {"f32": [1, 2]}, "arrive": {"i32": [-500, 0]}},
   "operators": [{"name": "fly", "operator": "arrival", "set": {"land": 1, "flight": 0.5, "power": 2}}]}"#;

#[test]
fn every_stone_comes_along() {
    let text = scene(
        "",
        &format!(
            r#",
  {{"name": "plain", "on": "rock", {WALL}}},
  {{"name": "copy", "on": "rock", "aside": [0, 20], "yaw": 30, {WALL}}},
  {{"name": "row", "on": "rock", "aside": [0, -20], "yaw": 90, {WALL}, "repeat": {{"count": 3, "along": "x", "gap": 4}}}}"#
        ),
        "",
    );
    let solved = solved(&text);
    let world = |name: &str| {
        let object = solved.scene.object(name).unwrap();
        let (table, _) = object.pieces().unwrap();
        let places = ["rest_place", "start_place"].map(|c| table.vec3s(c).unwrap().to_vec());
        (object.at, f64::from(object.yaw), places)
    };
    let (home, _, plain) = world("plain");
    for name in ["copy", "row/1", "row/2", "row/3"] {
        let (at, yaw, places) = world(name);
        let (sin, cos) = yaw.to_radians().sin_cos();
        for (own, first) in places.iter().flatten().zip(plain.iter().flatten()) {
            let [x, y, z] = [0, 1, 2].map(|i| f64::from(first[i] - home[i]));
            let there = [cos * x - sin * y, sin * x + cos * y, z];
            for i in 0..3 {
                let wanted = f64::from(at[i]) + there[i];
                assert!((f64::from(own[i]) - wanted).abs() < 1e-5, "{name}: {own:?}");
            }
        }
    }
    let row = |i: usize| solved.scene.object(&format!("row/{i}")).unwrap();
    assert_eq!(
        row(2).at[0] - row(1).at[0],
        5.0,
        "turned, a wall is 1 m wide"
    );
    let seeds = |i| row(i).pieces().unwrap().0.pieces(row(i).id()).unwrap()[0].seed;
    assert_ne!(seeds(1), seeds(2), "each copy has its own stones");
}

#[test]
fn split_keeps_the_picture_and_one_undo_takes_it_back() {
    let part = format!(
        r#""parts": {{"gate": {{"objects": [
   {{"name": "left", "class": "wall", "size": [2, "self", "self-1"], "inside": {{"left": 0}}}},
   {{"name": "right", "class": "wall", "size": [2, "self", "left"], "inside": {{"right": 0}}}},
   {{"name": "beam", "class": "wall", "size": ["self", "self", 1], "on": "left", "align": {{"x": "self"}}, "hangs": "rests on both"}}]}},
  "wall": {{"objects": [{{"name": "stones", {}}}]}}}}"#,
        WALL.replace("[4, 1, 2]", r#"["self", "self", "self"]"#)
    );
    let text = scene(
        &part,
        r#",
  {"name": "gate", "class": "wall", "size": [8, 2, 6], "on": "rock", "yaw": 20, "seen": "direct", "part": "gate", "repeat": {"count": 3, "around": "rock", "radius": 20}},
  {"name": "wall", "class": "wall", "size": [4, 1, 2], "on": "gate/2_beam", "part": "wall", "repeat": {"count": 2, "along": "x", "gap": 0.5}, "hangs": "looks over"},
  {"name": "guard", "class": "person", "size": [0.5, 0.4, 1.8], "on": "rock", "right_of": "gate/1", "gap": 1, "into": ["gate/1_right"]},
  {"name": "mat", "class": "free", "size_reason": "a mat", "size": ["gate/1-1", "gate/1", 0.1], "on": "rock"}"#,
        r#"{"name": "all", "members": ["gate", "wall/2"]}"#,
    );
    let text = text.replace(
        r#"{"pos": [0, -220, 60], "target": [0, 0, 20], "vfov": 40}"#,
        r#"[{"at": 0, "eye_z": 40, "vfov": 40, "want": {"gate/3_left": {"height": 5, "x": 40}}}]"#,
    );
    let before = value(&text);
    let first = unfold_value(&before)
        .unwrap()
        .solve(&Strikes::default())
        .unwrap()
        .scene;
    assert!(first.object("gate/1_left").unwrap().seen != Default::default());

    let one = split(&before, "gate").unwrap();
    let after = split(&one.scene, "wall").unwrap().scene;
    let plain = LayoutScene::read("split.json", &{
        let mut plain = after.clone();
        plain.as_object_mut().unwrap().remove("parts");
        plain.to_string()
    })
    .expect("only ordinary keys are left");
    assert!(!plain.objects.iter().any(|o| o.name.is_member()));
    assert_same_picture(&first, &solve(&plain, &Strikes::default()).unwrap().scene);
    assert!(
        one.names
            .contains(&("gate/2_beam".into(), "gate_2_beam".into()))
    );

    // One revision; one undo gives the scene of before, every byte of it.
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("scene.json");
    let store = SceneStore::create(&file, before.clone(), &NoopHook).unwrap();
    let bytes = std::fs::read(&file).unwrap();
    let (rev, _) = store.load().unwrap();
    let new = [
        ("objects", one.scene["objects"].clone()),
        ("groups", one.scene["groups"].clone()),
        ("shots", one.scene["shots"].clone()),
    ];
    store
        .set(&new, &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(store.load().unwrap(), (rev + 1, one.scene));
    store
        .undo(None, &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(store.load().unwrap().1, before);
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
}

#[test]
fn split_refuses_what_would_change_the_picture_or_a_name() {
    let pond = r#", {"name": "pond", "class": "stage", "size": [4, 4, 0.1], "on": "rock", "build": {"kind": "plane"}, "repeat": {"count": 2, "along": "x", "gap": 1}}"#;
    let code = |text: &str, name: &str| split(&value(text), name).unwrap_err().code;
    assert_eq!(code(&scene("", pond, ""), "pond"), "split.no_seed");
    let ring = scene(TOWER, RING, "");
    assert_eq!(code(&ring, "rock"), "split.nothing");
    assert_eq!(code(&ring, "tower/3"), "part.member");
    assert_eq!(code(&ring, "towr"), "scene.unknown_name");
    let taken = format!(
        r#"{RING}, {{"name": "tower_2_wall", "class": "rock", "size": [2, 2, 2], "on": "rock"}}"#
    );
    assert_eq!(
        code(&scene(TOWER, &taken, ""), "tower"),
        "scene.duplicate_name"
    );
}

#[test]
fn a_part_changes_all_its_uses_and_a_parameter_only_one() {
    let uses = r#",
  {"name": "west", "class": "tower", "size": [6, 6, 25], "on": "rock", "inside": {"left": 2}, "part": "tower"},
  {"name": "east", "class": "tower", "size": [6, 6, 25], "on": "rock", "part": "tower", "with": {"roof": 9}},
  {"name": "ring", "class": "tower", "size": [6, 6, 25], "on": "rock", "part": "tower", "repeat": {"count": 2, "around": "rock", "radius": 20}}"#;
    let before = value(&scene(TOWER, uses, ""));

    let mut look = before.clone();
    look["parts"]["tower"]["objects"][1]["look"] = json!("gold");
    let found = changes(&before, &look).unwrap();
    assert_eq!(found.parts[0].part, "tower");
    assert_eq!(found.parts[0].changed, ["west", "east", "ring"]);
    assert!(found.own.is_empty() && found.parts[0].same.is_empty());

    // East says its own height of the roof, so another default does not reach it.
    let mut both = before.clone();
    both["parts"]["tower"]["with"]["roof"]["default"] = json!(5);
    both["objects"][3]["with"]["roof"] = json!(10);
    let found = changes(&before, &both).unwrap();
    assert_eq!(
        (&found.parts[0].changed[..], &found.parts[0].same[..]),
        (&["west".into(), "ring".into()][..], &["east".into()][..])
    );
    assert_eq!(found.own.len(), 1);
    assert_eq!(
        (&*found.own[0].object, &found.own[0].keys[..]),
        ("east", &["with.roof".into()][..])
    );
    assert_eq!(found.own[0].members, ["east/wall", "east/roof"]);
    assert_eq!(changes(&before, &before).unwrap(), Default::default());
}

#[test]
fn one_member_alone_is_refused_with_the_three_ways() {
    let ring = value(&scene(TOWER, RING, ""));
    for path in ["tower/3", "tower/3_wall.look", "tower/3.size"] {
        let error = guard(&ring, path).unwrap_err();
        assert_eq!(error.code, "part.member");
        for way in [
            "(1) change the part \"tower\"",
            "rendom scene set tower.with.<name> <value>: roof (3 to 12 m)",
            "rendom scene split tower",
        ] {
            assert!(error.next.contains(way), "{}", error.next);
        }
    }
    assert_eq!(
        guard(&ring, "tower/9").unwrap_err().code,
        "scene.unknown_name"
    );
    assert_eq!(guard(&ring, "tower.with.roof"), Ok(()));
}

#[test]
fn a_seed_is_every_copys_own_until_it_is_given() {
    let part = r#""parts": {"block": {"with": {"seed": {"range": [0, 100000], "default": 0, "see": "other stones"}}, "objects": [
   {"name": "one", "class": "wall", "size": ["self", "self", "self"], "build": {"kind": "solid", "extra": {"seed": {"u32": ["$seed"]}}}}]}}"#;
    let seeds = |with: &str| {
        let row = format!(
            r#", {{"name": "row", "class": "wall", "size": [2, 2, 2], "on": "rock", "part": "block"{with}, "repeat": {{"count": 3, "along": "x", "gap": 1}}}}"#
        );
        let solved = solved(&scene(part, &row, ""));
        [1, 2, 3].map(|i| {
            let object = solved.scene.object(&format!("row/{i}_one")).unwrap();
            object.pieces().unwrap().0.pieces(object.id()).unwrap()[0].seed
        })
    };
    let own = seeds("");
    assert!(
        own[0] != own[1] && own[1] != own[2] && own[0] != own[2],
        "{own:?}"
    );
    assert_eq!(seeds(r#", "with": {"seed": 7}"#), [7, 7, 7]);
}

#[test]
fn mistakes_are_refused_with_their_code() {
    let west = |more: &str| {
        scene(
            TOWER,
            &format!(
                r#", {{"name": "west", "class": "tower", "size": [6, 6, 25], "on": "rock", "part": "tower"{more}}}"#
            ),
            "",
        )
    };
    let part = |old: &str, new: &str| {
        let changed = west("").replace(old, new);
        assert_ne!(changed, west(""), "{old}");
        changed
    };
    for (text, code, says) in [
        // A second place for a measure or a place.
        (
            west(r#", "with": {"height": 41}"#),
            "size.twice",
            "\"size\" at the object",
        ),
        (west(r#", "with": {"gap": 2}"#), "place.twice", "gap"),
        (
            part(
                r#""with": {"roof""#,
                r#""with": {"width": {"range": [1, 2], "default": 1, "see": "x"}, "roof""#,
            ),
            "size.twice",
            "width",
        ),
        (
            part(r#"["self", "self", "self-$roof"]"#, "[6, 6, 18]")
                .replace(r#"["self", "self", "$roof"]"#, "[6, 6, \"$roof\"]"),
            "size.twice",
            "the width of part",
        ),
        (
            west(r#", "right_of": "sea", "repeat": {"count": 3, "around": "rock", "radius": 9}"#),
            "place.twice",
            "right_of and repeat.around",
        ),
        (
            west(r#", "at": [1, 2]"#).replace(
                r#""on": "rock", "part""#,
                r#""on": "rock", "left_of": "sea", "part""#,
            ),
            "place.twice",
            "west/wall",
        ),
        // Knobs.
        (
            west(r#", "with": {"roof": 30}"#),
            "knob.outside",
            "allowed is 3 to 12 m",
        ),
        (west(r#", "with": {"roof": true}"#), "knob.outside", "true"),
        (
            west(r#", "with": {"rof": 5}"#),
            "scene.unknown_name",
            "nearest: roof",
        ),
        (
            part("self-$roof", "self-$rof"),
            "scene.unknown_name",
            "nearest: roof",
        ),
        (
            part(r#""look": "tile""#, r#""look": "$tile""#),
            "scene.unknown_name",
            "tile",
        ),
        (
            part(
                r#""with": {"roof""#,
                r#""with": {"windows": {"range": [0, 30], "default": 9, "see": "x"}, "roof""#,
            ),
            "part.idle_knob",
            "windows",
        ),
        (
            part(r#", "see": "how tall the pointed roof is""#, ""),
            "knob.invalid",
            "see",
        ),
        // Parts.
        (
            west("").replace(r#""part": "tower""#, r#""part": "towr""#),
            "scene.unknown_name",
            "nearest: tower",
        ),
        (
            part(r#""on": "wall""#, r#""on": "rock""#),
            "scene.unknown_name",
            "knows only its own members",
        ),
        (
            part(r#""on": "wall""#, r#""on": "wall", "part": "tower""#),
            "part.nested",
            "roof",
        ),
        (
            part(r#""name": "roof""#, r#""name": "2nd""#),
            "part.member_name",
            "2nd",
        ),
        (
            part(r#""self-$roof"]"#, r#""self-$roof-1"]"#),
            "part.box",
            "1.000 m short of the top",
        ),
        (
            west(r#", "build": {"kind": "plane"}"#),
            "scene.unknown_key",
            "build",
        ),
        (
            west("").replace(r#""size": [6, 6, 25], "#, ""),
            "size.missing",
            "west",
        ),
        // Objects.
        (
            west(r#", "rigth_of": "sea""#),
            "scene.unknown_key",
            "rigth_of",
        ),
        (
            west("").replace(r#""name": "west""#, r#""name": "west/1""#),
            "scene.stroke_name",
            "west_1",
        ),
        (
            west(r#", "repeat": {"count": 0, "along": "x", "gap": 1}"#),
            "repeat.invalid",
            "1 to 1000",
        ),
        (
            west(r#", "repeat": {"count": 2, "along": "x", "radius": 1}"#),
            "repeat.invalid",
            "radius",
        ),
        (
            west("").replace("[6, 6, 25]", r#"["west", 6, 25]"#),
            "place.circle",
            "west",
        ),
    ] {
        let (found, message) = refusal(&text);
        assert_eq!(found, code, "{message}");
        assert!(message.contains(says), "{says:?} is not in: {message}");
    }
    let error = unfold("scene.json", &west(r#", "with": {"roof": 30}"#)).unwrap_err();
    let place = error.place.expect("an error has its line");
    assert!(
        west("")
            .lines()
            .nth(place.line as usize - 1)
            .unwrap()
            .contains("\"west\"")
    );
    // The whole is judged by its class, though it is a group by now.
    let small = unfold("scene.json", &west("").replace("[6, 6, 25]", "[6, 6, 170]")).unwrap();
    let report = small.check(
        &small.solve(&Strikes::default()).unwrap(),
        &Strikes::default(),
    );
    assert!(
        report
            .errors
            .iter()
            .any(|e| e.code == "size.outside_class" && e.message.starts_with("west:")),
        "{:#?}",
        report.errors
    );
}

#[test]
fn a_castle_is_short_and_forty_towers_are_quick() {
    let mut castle = String::new();
    for i in 0..10 {
        let with = if i == 4 {
            r#", "with": {"roof": 12}"#
        } else {
            ""
        };
        castle += &format!(
            ",\n  {{\"name\": \"t{i}\", \"class\": \"tower\", \"size\": [8, 8, 30], \"on\": \"rock\", \"at\": [{}, 0], \"part\": \"tower\"{with}}}",
            i * 11 - 46
        );
    }
    let castle = scene(TOWER, &castle, "");
    assert_eq!(solved(&castle).scene.objects.len(), 22);
    assert!(castle.lines().count() < 60);

    let row = scene(
        TOWER,
        r#", {"name": "tower", "class": "tower", "size": [6, 6, 25], "on": "sea", "aside": [0, 100], "part": "tower", "repeat": {"count": 40, "along": "x", "gap": 4}}"#,
        "",
    );
    let start = std::time::Instant::now();
    assert_eq!(solved(&row).scene.objects.len(), 82);
    let took = start.elapsed();
    println!("40 towers unfolded, solved and checked in {took:?}");
    assert!(took.as_millis() < 200, "{took:?}");
}

#[test]
fn a_group_is_lifted_once() {
    let objects = r#",
  {"name": "west", "class": "tower", "size": [6, 6, 25], "on": "rock", "hangs": "a floating castle", "part": "tower"},
  {"name": "tray", "class": "stage", "size": [2, 2, 0.5], "on": "west"},
  {"name": "flag", "class": "wall", "size": [1, 1, 3], "on": "tray"},
  {"name": "hut", "class": "hall", "size": [10, 6, 6], "on": "rock", "left_of": "west", "gap": 9, "hangs": "floats too"}"#;
    // The tray is not in the group, but it stands on a member, and the flag in the group on it.
    let group = |lift: f32| {
        let group =
            format!(r#"{{"name": "castle", "members": ["west", "flag", "hut"], "lift": {lift}}}"#);
        let scene = solved(&scene(TOWER, objects, &group)).scene;
        ["west/wall", "west/roof", "tray", "flag", "hut"]
            .map(|name| scene.object(name).unwrap().at[2])
    };
    assert_eq!(group(4.0), group(0.0).map(|z| z + 4.0));
}

#[test]
fn a_renamed_object_can_be_read_and_keeps_its_stones() {
    let objects = format!(
        r#",
  {{"name": "stone", "class": "wall", "size": [2, 1, 2], "on": "rock"}},
  {{"name": "wall", "on": "rock", "aside": [0, 20], {WALL}}},
  {{"name": "west", "class": "tower", "size": [6, 6, 25], "on": "rock", "aside": [0, -20], "part": "tower"}},
  {{"name": "pond", "class": "stage", "size": [4, 4, 0.1], "on": "sea", "aside": [100, 0], "build": {{"kind": "plane"}}}}"#
    );
    let before = value(&scene(TOWER, &objects, ""));
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("scene.json");
    let store = SceneStore::create(&file, before.clone(), &NoopHook).unwrap();
    let rename = |old: &str, new: &str| {
        let done = store
            .rename(old, new, &Default::default(), &NoopHook)
            .unwrap();
        (done.written_seed.is_some(), done.seed_lost.is_some())
    };
    assert_eq!(rename("stone", "pebble"), (true, false));
    assert_eq!(rename("wall", "fence"), (true, false));
    assert_eq!(
        rename("pebble", "rubble"),
        (false, false),
        "it has its seed by now"
    );
    let picture = |scene: &Value| {
        unfold_value(scene)
            .unwrap()
            .solve(&Strikes::default())
            .unwrap()
            .scene
    };
    assert_same_picture(&picture(&before), &picture(&store.load().unwrap().1));
    // Where no seed can be written, the answer says so, and the scene can still be read.
    assert_eq!(rename("west", "east"), (false, true));
    assert_eq!(rename("pond", "lake"), (false, true));
    solved(&std::fs::read_to_string(&file).unwrap());
}

#[test]
fn a_castle_stays_short_when_the_store_writes_it() {
    let towers: String = (0..10)
        .map(|i| format!(r#", {{"name": "t{i}", "class": "tower", "size": [8, 8, 30], "on": "rock", "aside": [{}, 0], "part": "tower"}}"#, i * 11 - 50))
        .collect();
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("scene.json");
    let store = SceneStore::create(&file, value(&scene(TOWER, &towers, "")), &NoopHook).unwrap();
    store
        .set(
            &[("t4.with", json!({"roof": 9}))],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.lines().count() < 60, "{text}");
    assert_eq!(solved(&text).scene.objects.len(), 22);
}
