use rendom_core::{Name, Strikes, Tick};
use rendom_scene::{Scene, state_at};
use rendom_solid::{Capsule, Solid, What};
use std::path::Path;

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
    let solid = Solid::prepare(&scene, Path::new(".")).unwrap();
    let state = state_at(&scene, &Strikes::default(), Tick(0)).unwrap();
    let here = solid.at(&state);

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

    let cut = state_at(&scene, &Strikes::default(), Tick(48_000)).unwrap();
    assert_eq!(cut.shot, name("second"));
    let after = solid.at(&cut);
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

    let mut incomplete = cut.clone();
    incomplete.objects.pop();
    incomplete.objects.pop();
    let here = solid.at(&incomplete);
    let fault = here.below([5.0, 0.0, 3.0], 3.0, What::Ground).unwrap_err();
    assert_eq!(fault.code, "solid.cannot");
    assert!(fault.message.contains("ramp"));
    assert!(
        here.below([0.0, 0.0, 2.0], 2.0, What::Only(&name("stone")))
            .unwrap()
            .is_some()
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
        let solid = Solid::prepare(&scene, Path::new(".")).unwrap();
        let state = state_at(&scene, &Strikes::default(), Tick(0)).unwrap();
        let here = solid.at(&state);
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
    let solid = Solid::prepare(&scene, Path::new(".")).unwrap();
    let state = state_at(&scene, &Strikes::default(), Tick(0)).unwrap();
    let here = solid.at(&state);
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
    let solid = Solid::prepare(&scene, &folder).unwrap();
    let state = state_at(&scene, &Strikes::default(), Tick(0)).unwrap();
    let here = solid.at(&state);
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
    let mut scene = scene(&format!(
        r#"{{"name":"screen","class":"wall","size":[2,0.1,2],"at":[0,0,1],
        "build":{{"kind":"mesh","file":"screen.gltf","digest":"{digest}"}}}}"#
    ));
    let solid = Solid::prepare(&scene, &folder).unwrap();
    let state = state_at(&scene, &Strikes::default(), Tick(0)).unwrap();
    let here = solid.at(&state);
    let only = name("screen");
    let trace = |here: &rendom_solid::Here<'_>, x| {
        here.between([x, -1.0, 1.0], [x, 1.0, 1.0], What::Only(&only))
            .unwrap()
    };
    assert!(trace(&here, -0.5).is_some());
    assert!(trace(&here, 0.5).is_none());
    scene.objects[0].size = [0.0; 3];
    let off = state_at(&scene, &Strikes::default(), Tick(48_000)).unwrap();
    assert!(trace(&solid.at(&off), -0.5).is_none());
}
