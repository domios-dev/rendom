use rendom_core::{Column, FilmTime, FrameRate, Name, Strikes, Table, Tick};
use rendom_scene::{Performance, Performed, Scene, Snapshot};
use rendom_solid::{Capsule, Solid, What};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

fn scene(objects: &str) -> Scene {
    Scene::read(
        "solid.json",
        &format!(
            r#"{{"schema":"rendom.scene/1","name":"solid","seed":1,"frame":[960,540],
            "looks":{{"stone":{{"kind":"material.plain"}}}},
            "objects":[{objects}],
            "shots":[{{"name":"first","from":0,"to":1,
              "camera":[{{"at":0,"pos":[4,-6,4],"target":[0,0,1],"vfov":40}}]}},
              {{"name":"second","from":1,"to":2,
              "camera":[{{"at":1,"pos":[6,4,4],"target":[0,0,1],"vfov":40}}]}}]}}"#
        ),
    )
    .unwrap()
}

fn block(name: &str, at: [f32; 3], size: [f32; 3]) -> String {
    format!(r#"{{"name":"{name}","class":"block","at":{at:?},"size":{size:?},"look":"stone"}}"#)
}

fn name(text: &str) -> Name {
    Name::new(text).unwrap()
}

fn make_snapshot(scene: Scene, folder: &Path, strikes: Strikes) -> Snapshot {
    let end = scene.shots.last().unwrap().to.resolve(&strikes).unwrap();
    let time = FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end,
        strikes,
    };
    Snapshot::unperformed(scene, time, folder, 0).unwrap()
}

fn posed(snapshot: &Snapshot, body: Name, position: [f32; 3], scale: [f32; 3]) -> Snapshot {
    let table = Table::default()
        .with("place", Column::Vec3(vec![position; 121]))
        .with("turn", Column::Turn(vec![rendom_core::math::UPRIGHT; 121]))
        .with("scale", Column::Vec3(vec![scale; 121]));
    let from = Tick(0);
    let to = Tick(48_000);
    let window = Performed::new(
        from,
        to - Tick(1),
        Some(to),
        BTreeMap::from([(body, table)]),
        BTreeMap::new(),
        Table::default(),
        from,
    );
    let snapshot_rows = Performance {
        of: snapshot.id(),
        shots: BTreeMap::from([(name("first"), Arc::new(window))]),
    };
    snapshot.with_rows(Arc::new(snapshot_rows)).unwrap()
}

const BODY: Capsule = Capsule {
    radius: 0.3,
    height: 1.8,
};

#[test]
fn the_surface_at_each_moment_reports_name_place_and_lean() {
    let objects = [
        block("stone", [0.0, 0.0, -0.5], [4.0, 4.0, 1.0]),
        r#"{"name":"ramp","class":"block","at":[0,0,1],"size":[2,2,0.2],"pitch":30,
             "look":"stone","keys":[{"at":0},{"at":1,"pos":[5,0,1],"yaw":90,"scale":[2,1,1]}]}"#.into(),
        r#"{"name":"flat","class":"stage","at":[0,0,0],"size":[10,10,1],"look":"stone","build":{"kind":"plane"}}"#.into(),
    ];
    let scene = scene(&objects.join(","));
    let snapshot = make_snapshot(scene, Path::new("."), Strikes::default());
    let solid = Solid::prepare(&snapshot).unwrap();
    let film = snapshot.film();
    let state = film.state_at(Tick(0)).unwrap();
    let here = solid.at(film, &state).unwrap();

    let ground = here
        .below([0.0, 0.0, 2.0], 2.0, What::Ground)
        .unwrap()
        .unwrap();
    assert_eq!(ground.thing, name("ramp").object_id());
    assert_eq!(ground.look, Some(name("stone")));
    assert!((ground.place[2] - 1.11547).abs() < 0.0001, "{ground:?}");
    assert!((ground.up[1] + 0.5).abs() < 0.0001, "{ground:?}");
    assert_eq!(solid.left_out(), &[name("flat")]);
    for (thing, code) in [("flat", "solid.cannot"), ("absent", "solid.unknown")] {
        let error = here
            .below([0.0; 3], 10.0, What::Only(&name(thing)))
            .unwrap_err();
        assert_eq!(error.code, code);
    }

    let cut = film.state_at(Tick(48_000)).unwrap();
    assert_eq!(cut.shot, name("second"));
    let after = solid.at(film, &cut).unwrap();
    let touch = after
        .below([5.0, 0.0, 3.0], 2.0, What::Ground)
        .unwrap()
        .unwrap();
    assert_eq!(touch.thing, ground.thing);
    assert!((touch.up[0] - 0.5).abs() < 0.0001, "{touch:?}");
    assert_eq!(
        after
            .below([0.0, 0.0, 3.0], 3.0, What::Ground)
            .unwrap()
            .unwrap()
            .thing,
        name("stone").object_id()
    );
}

#[test]
fn a_capsule_distinguishes_doorways_one_centimetre_either_side_of_its_width() {
    for (opening, clear) in [(0.61, true), (0.59, false)] {
        let [from, to] = [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
        let jamb = (opening + 1.0) * 0.5;
        let scene = scene(
            &[
                block("left", [-jamb, 0.0, 1.1], [1.0, 0.2, 2.2]),
                block("right", [jamb, 0.0, 1.1], [1.0, 0.2, 2.2]),
                block("lintel", [0.0, 0.0, 2.1], [1.0, 0.2, 0.3]),
                block("floor", [0.0, 0.0, -0.25], [2.0, 4.0, 0.5]),
            ]
            .join(","),
        );
        let snapshot = make_snapshot(scene, Path::new("."), Strikes::default());
        let solid = Solid::prepare(&snapshot).unwrap();
        let film = snapshot.film();
        let state = film.state_at(Tick(0)).unwrap();
        let here = solid.at(film, &state).unwrap();
        assert!(
            here.between([0.0, -1.0, 1.0], [0.0, 1.0, 1.0], What::Walls)
                .unwrap()
                .is_none()
        );
        let hit = here.sweep(BODY, from, to, What::Walls).unwrap();
        assert_eq!(hit.is_none(), clear, "{opening}: {hit:?}");
        if let Some(hit) = hit {
            assert!((0.40..0.45).contains(&hit.share), "{hit:?}");
            assert!(
                [name("left").object_id(), name("right").object_id()].contains(&hit.touch.thing)
            );
        }
    }
}

#[test]
fn post_stair_and_initial_penetration() {
    let scene = scene(
        &[
            block("post", [0.31, 0.0, 1.35], [0.12, 0.12, 0.4]),
            block("stair", [2.0, 0.0, 0.1], [1.0, 1.0, 0.2]),
            block("wall", [5.0, 0.0, 1.5], [1.5, 1.0, 3.0]),
        ]
        .join(","),
    );
    let snapshot = make_snapshot(scene, Path::new("."), Strikes::default());
    let solid = Solid::prepare(&snapshot).unwrap();
    let film = snapshot.film();
    let state = film.state_at(Tick(0)).unwrap();
    let here = solid.at(film, &state).unwrap();
    for z in [0.45, 1.35] {
        assert!(
            here.between([0.0, -1.0, z], [0.0, 1.0, z], What::Walls)
                .unwrap()
                .is_none()
        );
    }
    let post = here
        .sweep(BODY, [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], What::Walls)
        .unwrap()
        .unwrap();
    assert_eq!(post.touch.thing, name("post").object_id());
    assert!((0.35..0.45).contains(&post.share), "{post:?}");

    let stair = here
        .sweep(BODY, [2.0, -1.0, 0.0], [2.0, 1.0, 0.0], What::Walls)
        .unwrap()
        .unwrap();
    assert_eq!(stair.touch.thing, name("stair").object_id());
    assert!((0.10..0.13).contains(&stair.share), "{stair:?}");
    assert!(
        here.sweep(BODY, [2.0, -1.0, 0.21], [2.0, 1.0, 0.21], What::Walls)
            .unwrap()
            .is_none()
    );

    let wall = here
        .sweep(BODY, [5.0, 0.0, 0.0], [5.0, 1.0, 0.0], What::Walls)
        .unwrap()
        .unwrap();
    assert_eq!(wall.share, 0.0);
    assert_eq!(wall.touch.thing, name("wall").object_id());
}

#[test]
fn the_same_triangle_tree_serves_a_real_door_and_a_scaled_instance() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let bytes = rendom_mesh::Bytes::read(&folder.join("portal.gltf")).unwrap();
    let digest = rendom_mesh::digest(&bytes);
    let mesh = |name, width, x| {
        format!(
            r#"{{"name":"{name}","class":"wall","size":[{width},0.1,3],"at":[{x},0,1.5],
        "build":{{"kind":"mesh","file":"portal.gltf","digest":"{digest}"}}}}"#
        )
    };
    let scene = scene(
        &[
            mesh("wide", 4.0, 0.0),
            mesh("narrow", 4.0 * 0.59 / 0.61, 8.0),
        ]
        .join(","),
    );
    let snapshot = make_snapshot(scene, &folder, Strikes::default());
    let solid = Solid::prepare(&snapshot).unwrap();
    let film = snapshot.film();
    let state = film.state_at(Tick(0)).unwrap();
    let here = solid.at(film, &state).unwrap();
    for (x, clear) in [(0.0, true), (8.0, false)] {
        assert!(
            here.between([x, -1.0, 1.0], [x, 1.0, 1.0], What::Walls)
                .unwrap()
                .is_none()
        );
        let hit = here
            .sweep(BODY, [x, -1.0, 0.0], [x, 1.0, 0.0], What::Walls)
            .unwrap();
        assert_eq!(hit.is_none(), clear, "{hit:?}");
        if let Some(hit) = hit {
            assert_eq!(hit.touch.thing, name("narrow").object_id());
            assert!((0.46..0.49).contains(&hit.share), "{hit:?}");
        }
    }
}

#[test]
fn alpha_cut_and_zero_scale_have_holes() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let bytes = rendom_mesh::Bytes::read(&folder.join("screen.gltf")).unwrap();
    let digest = rendom_mesh::digest(&bytes);
    let scene = scene(&format!(
        r#"{{"name":"screen","class":"wall","size":[2,0.1,2],"at":[0,0,1],
        "build":{{"kind":"mesh","file":"screen.gltf","digest":"{digest}"}}}}"#
    ));
    let snapshot = make_snapshot(scene, &folder, Strikes::default());
    let solid = Solid::prepare(&snapshot).unwrap();
    let film = snapshot.film();
    let state = film.state_at(Tick(0)).unwrap();
    let here = solid.at(film, &state).unwrap();
    let only = name("screen");
    let trace = |here: &rendom_solid::Here<'_>, x| {
        here.between([x, -1.0, 1.0], [x, 1.0, 1.0], What::Only(&only))
            .unwrap()
    };
    assert!(trace(&here, -0.5).is_some());
    assert!(trace(&here, 0.5).is_none());
    assert_eq!(
        solid.enclosure(&only).unwrap(),
        rendom_solid::Enclosure::Cut
    );
    let hit = here
        .sweep(BODY, [0.5, -1.0, 0.0], [0.5, 1.0, 0.0], What::Walls)
        .unwrap()
        .unwrap();
    assert_eq!(hit.touch.thing, only.object_id());
    let switched_off = posed(&snapshot, only.clone(), [0.0, 0.0, 1.0], [0.0; 3]);
    let film = switched_off.film();
    let off = film.state_at(Tick(0)).unwrap();
    assert!(trace(&solid.at(film, &off).unwrap(), -0.5).is_none());
}

fn fixtures() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn mesh_object(name: &str, file: &str, at: [f32; 3], size: [f32; 3]) -> String {
    let bytes = rendom_mesh::Bytes::read(&fixtures().join(file)).unwrap();
    let digest = rendom_mesh::digest(&bytes);
    format!(
        r#"{{"name":"{name}","class":"free","at":{at:?},"size":{size:?},
        "build":{{"kind":"mesh","file":"{file}","digest":"{digest}"}}}}"#
    )
}

/// A level floor of `count` by `count` tiles, two triangles each, written as a glTF file.
fn tiled_floor(folder: &Path, count: u32) {
    let mut bytes = Vec::new();
    for y in 0..=count {
        for x in 0..=count {
            for value in [x as f32, 0.0, -(y as f32)] {
                bytes.extend(value.to_le_bytes());
            }
        }
    }
    let corners = (count + 1) * (count + 1);
    let places = bytes.len();
    for y in 0..count {
        for x in 0..count {
            let a = y * (count + 1) + x;
            let (b, c, d) = (a + 1, a + count + 2, a + count + 1);
            for index in [a, b, c, a, c, d] {
                bytes.extend(index.to_le_bytes());
            }
        }
    }
    let indices = bytes.len() - places;
    std::fs::write(folder.join("tiles.bin"), &bytes).unwrap();
    std::fs::write(
        folder.join("tiles.gltf"),
        format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],
"buffers":[{{"byteLength":{},"uri":"tiles.bin"}}],
"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{places}}},{{"buffer":0,"byteOffset":{places},"byteLength":{indices}}}],
"accessors":[{{"bufferView":0,"componentType":5126,"count":{corners},"type":"VEC3","min":[0,0,-{count}],"max":[{count},0,0]}},
{{"bufferView":1,"componentType":5125,"count":{},"type":"SCALAR"}}]}}"#,
            bytes.len(),
            count * count * 6
        ),
    )
    .unwrap();
}

/// Sixteen tiles put their seams on exact numbers; twenty do not.
#[test]
fn a_ray_exactly_over_a_seam_of_twenty_tiles_finds_the_floor() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("seams");
    std::fs::create_dir_all(&folder).unwrap();
    tiled_floor(&folder, 20);
    let digest =
        rendom_mesh::digest(&rendom_mesh::Bytes::read(&folder.join("tiles.gltf")).unwrap());
    let mut lost = Vec::new();
    for (shift, side) in [
        (0.0, 10.0),
        (0.1, 10.0),
        (0.0, 13.0),
        (0.1, 13.0),
        (37.7, 7.1),
    ] {
        let scene = scene(&format!(
            r#"{{"name":"tiles","class":"free","at":[{shift},{shift},0.5],"size":[{side},{side},0.1],
        "build":{{"kind":"mesh","file":"tiles.gltf","digest":"{digest}"}}}}"#
        ));
        let snapshot = make_snapshot(scene, &folder, Strikes::default());
        let solid = Solid::prepare(&snapshot).unwrap();
        let film = snapshot.film();
        let state = film.state_at(Tick(0)).unwrap();
        let here = solid.at(film, &state).unwrap();
        for i in 0..20_000_u32 {
            let seam = shift + side * ((1 + i % 19) as f32 / 20.0 - 0.5);
            let along = shift + side * ((i as f32 + 0.5) / 20_000.0 - 0.5) * 0.98;
            let p = if i % 2 == 0 {
                [seam, along, 2.0]
            } else {
                [along, seam, 2.0]
            };
            // Straight down, and aslant to the same point of the seam.
            let down = here.below(p, 2.0, What::Ground).unwrap();
            let aslant = here
                .between(
                    [p[0] + 0.7, p[1] - 0.4, 2.0],
                    [p[0] - 0.7, p[1] + 0.4, -1.0],
                    What::Walls,
                )
                .unwrap();
            if down.is_none() || aslant.is_none() {
                lost.push((shift, side, p, down.is_some(), aslant.is_some()));
            }
        }
    }
    assert!(lost.is_empty(), "{} lost, first {:?}", lost.len(), lost[0]);
}

#[test]
fn seams_and_corners_stay_solid_through_translation_and_scale() {
    for (shift, scale) in [(0.0, 1.0), (0.1, 1.0), (0.0, 1.3), (0.1, 1.3)] {
        let side = 9.6 * scale;
        let scene = scene(&mesh_object(
            "tiles",
            "review_floor.gltf",
            [shift, shift, 0.5],
            [side, side, 0.1],
        ));
        let snapshot = make_snapshot(scene, &fixtures(), Strikes::default());
        let solid = Solid::prepare(&snapshot).unwrap();
        let film = snapshot.film();
        let state = film.state_at(Tick(0)).unwrap();
        let here = solid.at(film, &state).unwrap();
        assert_eq!(
            solid.enclosure(&name("tiles")).unwrap(),
            rendom_solid::Enclosure::Open
        );
        for x in 1..16 {
            for y in 1..16 {
                let diagonals = (1..=24).map(|i| {
                    let u = i as f32 / 29.0;
                    (u, 1.0 - u)
                });
                for (u, v) in [(0.0, 0.0), (0.25, 0.0), (0.0, 0.7)]
                    .into_iter()
                    .chain(diagonals)
                {
                    let p = [
                        shift + side * ((x as f32 + u) / 16.0 - 0.5),
                        shift + side * ((y as f32 + v) / 16.0 - 0.5),
                        2.0,
                    ];
                    let hit = here
                        .below(p, 2.0, What::Ground)
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!("lost floor at {p:?}; shift {shift}, scale {scale}")
                        });
                    assert!(hit.up[2] > 0.99999, "{hit:?}");
                    assert!((hit.distance_m - 1.5).abs() < 1e-5);
                    assert!((hit.share - 0.75).abs() < 1e-5);
                    let under = here
                        .between([p[0], p[1], 0.0], p, What::Walls)
                        .unwrap()
                        .unwrap();
                    assert!(under.up[2] < -0.99999, "{under:?}");
                }
            }
        }
        let mut seed = 41_u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        for _ in 0..20_000 {
            let x = 1 + draw() % 14;
            let y = 1 + draw() % 14;
            let u = draw() as f32 / 16_777_216.0;
            let p = [
                shift + side * ((x as f32 + u) / 16.0 - 0.5),
                shift + side * ((y as f32 + 1.0 - u) / 16.0 - 0.5),
                2.0,
            ];
            assert!(
                here.below(p, 2.0, What::Ground).unwrap().is_some(),
                "lost diagonal at {p:?}; tile ({x}, {y}), u {u}, shift {shift}, scale {scale}"
            );
        }
    }
}

#[test]
fn closed_shells_count_crossings_and_correct_reversed_winding() {
    let scene = scene(&mesh_object(
        "shells",
        "review_shells.gltf",
        [0.0, 0.0, 3.5],
        [2.0, 2.0, 7.0],
    ));
    let snapshot = make_snapshot(scene, &fixtures(), Strikes::default());
    let solid = Solid::prepare(&snapshot).unwrap();
    let film = snapshot.film();
    let state = film.state_at(Tick(0)).unwrap();
    let here = solid.at(film, &state).unwrap();
    assert_eq!(
        solid.enclosure(&name("shells")).unwrap(),
        rendom_solid::Enclosure::Reversed
    );
    for foot in [0.5, 4.5] {
        let hit = here
            .sweep(BODY, [0.0, 0.0, foot], [0.03, 0.0, foot], What::Walls)
            .unwrap()
            .unwrap();
        assert_eq!(hit.share, 0.0);
        assert_eq!(hit.touch.thing, name("shells").object_id());
        assert_eq!(hit.touch.up, [0.0, 0.0, 1.0]);
    }
    let short = Capsule {
        radius: 0.1,
        height: 0.3,
    };
    assert!(
        here.sweep(short, [0.0, 0.0, 3.3], [0.03, 0.0, 3.3], What::Walls)
            .unwrap()
            .is_none()
    );
    let from_inside = here
        .between([0.0, 0.0, 1.0], [0.0, 0.0, 3.5], What::Walls)
        .unwrap()
        .unwrap();
    assert_eq!(from_inside.up, [0.0, 0.0, 1.0]);
}

#[test]
fn capsule_contact_is_scale_independent_at_1_8_cm_18_cm_and_1_8_m() {
    for scale in [0.01_f32, 0.1, 1.0] {
        let scene = scene(&mesh_object(
            "oblique",
            "review_oblique.gltf",
            [0.0, 0.13, 2.0].map(|x| x * scale),
            [8.0, 0.6, 8.0].map(|x| x * scale),
        ));
        let snapshot = make_snapshot(scene, &fixtures(), Strikes::default());
        let solid = Solid::prepare(&snapshot).unwrap();
        let film = snapshot.film();
        let state = film.state_at(Tick(0)).unwrap();
        let here = solid.at(film, &state).unwrap();
        let body = Capsule {
            radius: 0.3 * scale,
            height: 1.8 * scale,
        };
        let norm = (1.0_f32 + 0.075_f32.powi(2) + 0.01125_f32.powi(2)).sqrt();
        for row in 0..21 {
            let x = -0.5 + row as f32 / 20.0;
            let y = 0.1525 + 0.075 * x + 0.01125 * 0.3 - 0.3 * norm;
            let expected = 0.5 * (y + 1.0);
            let hit = here
                .sweep(
                    body,
                    [x * scale, -scale, 0.0],
                    [x * scale, scale, 0.0],
                    What::Walls,
                )
                .unwrap()
                .unwrap();
            assert!(
                (hit.touch.share - expected).abs() <= 0.00025,
                "{scale} at {x}: expected {expected}, {hit:?}"
            );
            assert!(hit.share < hit.touch.share);
        }

        // The narrow opening only catches the round shoulder against the line
        // where the wall ends. This is a shallow impact even at full scale.
        let door_scene = crate::scene(&mesh_object(
            "door",
            "portal.gltf",
            [0.0, 0.0, 1.5 * scale],
            [4.0 * 0.59 / 0.61 * scale, 0.1 * scale, 3.0 * scale],
        ));
        let snapshot = make_snapshot(door_scene, &fixtures(), Strikes::default());
        let solid = Solid::prepare(&snapshot).unwrap();
        let film = snapshot.film();
        let state = film.state_at(Tick(0)).unwrap();
        let here = solid.at(film, &state).unwrap();
        for offset in 0..10 {
            let x = offset as f32 * 0.001;
            let across = 0.295 - x;
            let expected = 0.5 * (1.0 - (0.3_f32.powi(2) - across * across).sqrt());
            let hit = here
                .sweep(
                    body,
                    [x * scale, -scale, 0.0],
                    [x * scale, scale, 0.0],
                    What::Walls,
                )
                .unwrap()
                .unwrap();
            assert!(
                (hit.touch.share - expected).abs() <= 0.0007,
                "{scale} at {x}: expected {expected}, {hit:?}"
            );
        }
    }
}

#[test]
fn walking_keeps_the_floor_and_slides_at_origin_and_two_kilometres() {
    let angle = 20_f32.to_radians();
    let height = 0.35;
    let lift = BODY.radius * (angle.cos().recip() - 1.0);
    for offset in [0.0, 2_000.0] {
        let mut ramp = block(
            "slope",
            [offset + 5.0, offset + 100.0, 0.0],
            [2.0, 240.0, 0.2],
        );
        ramp.pop();
        ramp.push_str(r#","pitch":20}"#);
        let scene = scene(
            &[
                block(
                    "wall",
                    [offset - 0.51, offset + 100.0, 1.5],
                    [1.0, 240.0, 3.0],
                ),
                block("floor", [offset, offset + 100.0, -0.5], [3.0, 240.0, 1.0]),
                ramp,
                block(
                    "lower",
                    [offset + 9.0, offset + 100.0, height / 2.0],
                    [2.0, 240.0, height],
                ),
                block(
                    "upper",
                    [offset + 8.0, offset + 100.0, height],
                    [1.0, 240.0, height * 2.0],
                ),
            ]
            .join(","),
        );
        let snapshot = make_snapshot(scene, &fixtures(), Strikes::default());
        let solid = Solid::prepare(&snapshot).unwrap();
        let film = snapshot.film();
        let state = film.state_at(Tick(0)).unwrap();
        let here = solid.at(film, &state).unwrap();
        for (start, stop, base) in [
            (
                [offset + 0.75, offset, 0.0],
                [offset - 0.5, offset, 0.0],
                "floor",
            ),
            (
                [offset + 9.5, offset, height],
                [offset + 8.1, offset, height],
                "lower",
            ),
        ] {
            let hit = here.sweep(BODY, start, stop, What::Walls).unwrap().unwrap();
            assert!(
                (hit.touch.share - hit.share) * (start[0] - stop[0]) >= 0.00099,
                "{hit:?}"
            );
            let x = start[0] + (stop[0] - start[0]) * hit.share;
            for step in 0..4000 {
                let from = [x, offset + step as f32 * 0.05, start[2]];
                let to = [x, offset + (step + 1) as f32 * 0.05, start[2]];
                assert!(
                    here.sweep(BODY, from, to, What::Walls).unwrap().is_none(),
                    "{base} stopped at {from:?}"
                );
                let floor = here.below(to, 0.02, What::Ground).unwrap().unwrap();
                assert_eq!(floor.thing, name(base).object_id());
                assert_eq!(
                    here.below(floor.place, 0.0, What::Ground)
                        .unwrap()
                        .unwrap()
                        .thing,
                    floor.thing
                );
            }
        }
        let foot = |step: u32| {
            let y = offset + step as f32 * 0.05;
            let ground = here
                .below([offset + 5.0, y, 60.0], 120.0, What::Ground)
                .unwrap()
                .unwrap();
            assert_eq!(ground.thing, name("slope").object_id());
            assert_eq!(
                here.below(ground.place, 0.0, What::Ground)
                    .unwrap()
                    .unwrap()
                    .thing,
                ground.thing
            );
            [offset + 5.0, y, ground.place[2] + lift]
        };
        let mut from = foot(0);
        for step in 1..=4000 {
            let to = foot(step);
            let hit = here.sweep(BODY, from, to, What::Walls).unwrap();
            assert!(hit.is_none(), "slope stopped at {from:?}: {hit:?}");
            from = to;
        }
    }
}

#[test]
fn a_group_selects_its_members_without_hiding_them() {
    let mut scene = scene(
        &[
            block("near", [0.0, 0.0, 0.0], [1.0; 3]),
            block("far", [0.0, 1.0, 0.0], [1.0; 3]),
            block("outside", [0.0, -2.0, 0.0], [1.0; 3]),
        ]
        .join(","),
    );
    scene.groups = vec![
        rendom_scene::Group {
            name: name("inner"),
            members: vec![name("near")],
            scale: None,
        },
        rendom_scene::Group {
            name: name("outer"),
            members: vec![name("inner"), name("far"), name("near")],
            scale: None,
        },
    ];
    let snapshot = make_snapshot(scene, &fixtures(), Strikes::default());
    let solid = Solid::prepare(&snapshot).unwrap();
    let film = snapshot.film();
    let state = film.state_at(Tick(0)).unwrap();
    let here = solid.at(film, &state).unwrap();
    assert!(here.left_out().next().is_none());
    let touch = here
        .between(
            [0.0, -4.0, 0.0],
            [0.0, 3.0, 0.0],
            What::Only(&name("outer")),
        )
        .unwrap()
        .unwrap();
    assert_eq!(touch.thing, name("near").object_id());
    assert_eq!(touch.distance_m, 3.5);
    assert_eq!(touch.share, 0.5);
    let touch = here
        .sweep(
            BODY,
            [0.0, -4.0, -0.5],
            [0.0, 3.0, -0.5],
            What::Only(&name("outer")),
        )
        .unwrap()
        .unwrap();
    assert_eq!(touch.touch.thing, name("near").object_id());
}

#[test]
fn a_gpu_only_object_does_not_remove_the_other_ground() {
    let original = include_str!("../../../tests/fixtures/first/scene.json");
    let source = original.replace(
        "\"field.slang\"}",
        r#""field.slang", "operators": [{"name":"sink","about":"down","file":"sink.slang",
            "reads":[{"name":"place","kind":"vec3"}],"writes":[{"name":"place","kind":"vec3"}],"parameters":{}}]}"#,
    );
    let start = source.find(r#""operators": [{"name": "fly""#).unwrap();
    let end = start + source[start..].find("}}]").unwrap() + 3;
    let scene = Scene::read("scene.json", &format!("{}{}{}", &source[..start],
        r#""operators":[{"name":"down","operator":"sink"},{"name":"still","operator":"stop","inputs":["down"],"set":{"at":"box.hit"}}]"#,
        &source[end..]
    )).unwrap();
    let mut strikes = Strikes::default();
    strikes.0.insert(name("box.hit"), Tick(48_000));
    strikes.0.insert(name("cut"), Tick(96_000));
    let snapshot = make_snapshot(scene, &fixtures(), strikes);
    let solid = Solid::prepare(&snapshot).unwrap();
    let film = snapshot.film();
    let state = film.state_at(Tick(0)).unwrap();
    let here = solid.at(film, &state).unwrap();
    let fly = name("flying_box");
    assert!(here.left_out().any(|name| *name == fly));
    let place = [0.9, 0.6, 4.0];
    assert_eq!(
        here.below(place, 5.0, What::Ground).unwrap().unwrap().thing,
        name("still_box").object_id()
    );
    assert_eq!(
        here.below(place, 5.0, What::Only(&fly)).unwrap_err().code,
        "solid.cannot"
    );
}

#[test]
fn an_edited_or_reloaded_scene_needs_fresh_solid_geometry() {
    let scene = scene(&mesh_object(
        "ground",
        "review_floor.gltf",
        [0.0, 0.0, 0.5],
        [9.6, 9.6, 0.1],
    ));
    let prepared = make_snapshot(scene.clone(), &fixtures(), Strikes::default());
    let solid = Solid::prepare(&prepared).unwrap();
    let mut edited = scene.clone();
    edited.objects[0].pitch = 45.0;
    for replacement in [edited, scene] {
        let replacement = make_snapshot(replacement, &fixtures(), Strikes::default());
        let film = replacement.film();
        let state = film.state_at(Tick(0)).unwrap();
        let error = solid
            .at(film, &state)
            .err()
            .expect("a different scene needs preparation");
        assert_eq!(error.code, "solid.other_scene");
        assert!(error.next.contains("prepare"));
    }
}

#[test]
fn a_new_row_window_moves_surfaces_without_repreparing_the_scene() {
    let scene = scene(&block("moving", [0.0; 3], [1.0; 3]));
    let snapshot = make_snapshot(scene, &fixtures(), Strikes::default());
    let current = posed(&snapshot, name("moving"), [0.0, 0.0, 1.0], [1.0; 3]);
    let solid = Solid::prepare(&current).unwrap();
    let updated = posed(&current, name("moving"), [5.0, 0.0, 2.0], [1.0; 3]);
    let film = updated.film();
    let state = film.state_at(Tick(0)).unwrap();
    let here = solid.at(film, &state).unwrap();
    assert!(
        here.below([0.0, 0.0, 4.0], 4.0, What::Ground)
            .unwrap()
            .is_none()
    );
    let moved = here
        .below([5.0, 0.0, 4.0], 4.0, What::Ground)
        .unwrap()
        .unwrap();
    assert_eq!(moved.thing, name("moving").object_id());
    assert!((moved.place[2] - 2.5).abs() < 1.0e-5);
}
