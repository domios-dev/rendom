//! Focused tests for plant wind maps, hierarchical length-preserving wind motion,
//! bones-to-wind baking, character brushing, and unchanged plants without a wind map.

use rendom_core::math::{dot, sub};
use rendom_mesh::{
    BoneChainWind, BoneJointWind, BoneNode, BonesWindMeta, BrushObstacle, Corner, Foliage,
    FoliageSpecies, Joint, Material, Mesh, Part, PlantKind, Skeleton, SkinWeight, WindBranch,
    WindCorner, WindRole, WindSample, bake_from_skeleton, eval_wind_pose,
};

fn make_branch_tree_mesh(with_wind: bool) -> Mesh {
    // Trunk from z=0 to z=3, bough from (0,0,2) to (1.5,0,3.2), twig from (1.5,0,3.2) to (2.1,0.4,3.5),
    // plus a leaf quad attached at twig tip (2.1,0.4,3.5).
    let corners = vec![
        // Trunk base & top
        Corner { place: [0.0, 0.0, 0.0], normal: [1.0, 0.0, 0.0], uv: [0.0, 0.0], colour: [1.0; 4] },
        Corner { place: [0.2, 0.0, 0.0], normal: [1.0, 0.0, 0.0], uv: [1.0, 0.0], colour: [1.0; 4] },
        Corner { place: [0.0, 0.0, 3.0], normal: [1.0, 0.0, 0.0], uv: [0.0, 1.0], colour: [1.0; 4] },
        // Primary bough base & tip
        Corner { place: [0.0, 0.0, 2.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0], colour: [1.0; 4] },
        Corner { place: [1.5, 0.0, 3.2], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0], colour: [1.0; 4] },
        Corner { place: [1.5, 0.1, 3.2], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0], colour: [1.0; 4] },
        // Twig base & tip
        Corner { place: [1.5, 0.0, 3.2], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0], colour: [1.0; 4] },
        Corner { place: [2.1, 0.4, 3.5], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0], colour: [1.0; 4] },
        Corner { place: [2.1, 0.45, 3.5], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0], colour: [1.0; 4] },
        // Leaf card (stalk at index 9, tip at index 10 & 11)
        Corner { place: [2.1, 0.4, 3.5], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0], colour: [1.0; 4] },
        Corner { place: [2.35, 0.55, 3.6], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0], colour: [1.0; 4] },
        Corner { place: [2.30, 0.35, 3.65], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0], colour: [1.0; 4] },
    ];
    let triangles = vec![[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]];
    let parts = vec![
        Part { node: "bark".into(), material: 0, first: 0, count: 3, cut: false },
        Part { node: "leaves".into(), material: 1, first: 3, count: 1, cut: true },
    ];
    let materials = vec![
        Material { name: "bark".into(), ..Material::default() },
        Material { name: "leaves".into(), cut: Some(0.5), ..Material::default() },
    ];

    let foliage = with_wind.then(|| {
        let branches = vec![
            WindBranch {
                parent: -1,
                level: 0,
                role: WindRole::Sways,
                pivot: [0.0, 0.0, 0.0],
                tip: [0.0, 0.0, 3.0],
                radius: 0.22,
                stiffness: 0.9,
                damping: 0.35,
                phase: 0.1,
                drag: 0.9,
            },
            WindBranch {
                parent: 0,
                level: 1,
                role: WindRole::Sways,
                pivot: [0.0, 0.0, 2.0],
                tip: [1.5, 0.0, 3.2],
                radius: 0.08,
                stiffness: 0.45,
                damping: 0.35,
                phase: 0.45,
                drag: 1.1,
            },
            WindBranch {
                parent: 1,
                level: 2,
                role: WindRole::Sways,
                pivot: [1.5, 0.0, 3.2],
                tip: [2.1, 0.4, 3.5],
                radius: 0.025,
                stiffness: 0.18,
                damping: 0.30,
                phase: 0.82,
                drag: 1.3,
            },
        ];
        let wc = vec![
            // Trunk
            WindCorner { branch_id: 0, level: 0, role: WindRole::Sways, branch_along: 0.0, stiffness: 0.9, leaf_flutter: 0.0, phase: 0.1, trunk_flex: 0.0, pivot: [0.0, 0.0, 0.0] },
            WindCorner { branch_id: 0, level: 0, role: WindRole::Sways, branch_along: 0.0, stiffness: 0.9, leaf_flutter: 0.0, phase: 0.1, trunk_flex: 0.0, pivot: [0.0, 0.0, 0.0] },
            WindCorner { branch_id: 0, level: 0, role: WindRole::Sways, branch_along: 1.0, stiffness: 0.9, leaf_flutter: 0.0, phase: 0.1, trunk_flex: 1.0, pivot: [0.0, 0.0, 0.0] },
            // Bough
            WindCorner { branch_id: 1, level: 1, role: WindRole::Sways, branch_along: 0.0, stiffness: 0.45, leaf_flutter: 0.0, phase: 0.45, trunk_flex: 0.67, pivot: [0.0, 0.0, 2.0] },
            WindCorner { branch_id: 1, level: 1, role: WindRole::Sways, branch_along: 1.0, stiffness: 0.45, leaf_flutter: 0.0, phase: 0.45, trunk_flex: 0.95, pivot: [0.0, 0.0, 2.0] },
            WindCorner { branch_id: 1, level: 1, role: WindRole::Sways, branch_along: 1.0, stiffness: 0.45, leaf_flutter: 0.0, phase: 0.45, trunk_flex: 0.95, pivot: [0.0, 0.0, 2.0] },
            // Twig
            WindCorner { branch_id: 2, level: 2, role: WindRole::Sways, branch_along: 0.0, stiffness: 0.18, leaf_flutter: 0.0, phase: 0.82, trunk_flex: 0.95, pivot: [1.5, 0.0, 3.2] },
            WindCorner { branch_id: 2, level: 2, role: WindRole::Sways, branch_along: 1.0, stiffness: 0.18, leaf_flutter: 0.0, phase: 0.82, trunk_flex: 1.0, pivot: [1.5, 0.0, 3.2] },
            WindCorner { branch_id: 2, level: 2, role: WindRole::Sways, branch_along: 1.0, stiffness: 0.18, leaf_flutter: 0.0, phase: 0.82, trunk_flex: 1.0, pivot: [1.5, 0.0, 3.2] },
            // Leaf
            WindCorner { branch_id: 2, level: 3, role: WindRole::Sways, branch_along: 1.0, stiffness: 0.12, leaf_flutter: 0.0, phase: 0.82, trunk_flex: 1.0, pivot: [2.1, 0.4, 3.5] },
            WindCorner { branch_id: 2, level: 3, role: WindRole::Sways, branch_along: 1.0, stiffness: 0.12, leaf_flutter: 1.0, phase: 0.87, trunk_flex: 1.0, pivot: [2.1, 0.4, 3.5] },
            WindCorner { branch_id: 2, level: 3, role: WindRole::Sways, branch_along: 1.0, stiffness: 0.12, leaf_flutter: 0.9, phase: 0.91, trunk_flex: 1.0, pivot: [2.1, 0.4, 3.5] },
        ];
        Foliage {
            species: FoliageSpecies::default(),
            branches,
            corners: wc,
            middle: None,
            voxels: None,
            impostor: None,
        }
    });

    Mesh {
        corners,
        triangles,
        parts,
        materials,
        pictures: Vec::new(),
        bounds: [[0.0, 0.0, 0.0], [2.4, 0.6, 3.7]],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage,
        ignored: Vec::new(),
    }
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

#[test]
fn plant_without_wind_map_is_bit_identical() {
    let mesh = make_branch_tree_mesh(false);
    let sample = WindSample {
        velocity: [18.0, 4.0, 0.0],
        mean_velocity: [14.0, 3.0, 0.0],
        time: 2.75,
        world_origin: [10.0, -5.0, 0.0],
        seed: 42,
        gust_wave: 0.8,
    };
    let bent = eval_wind_pose(&mesh, &sample, &[]);
    for (i, c) in mesh.corners.iter().enumerate() {
        assert_eq!(bent.places[i], c.place, "corner {i} moved without a wind map");
        assert_eq!(bent.normals[i], c.normal, "normal {i} changed without a wind map");
    }
}

#[test]
fn frame_alone_equals_frame_in_a_row_bit_identically() {
    let mesh = make_branch_tree_mesh(true);
    let make_sample = |frame: u32| WindSample {
        velocity: [9.0 + (frame as f32 * 0.13).sin() * 4.0, 2.0, 0.0],
        mean_velocity: [8.0, 1.5, 0.0],
        time: frame as f32 / 24.0,
        world_origin: [3.0, 7.0, 0.0],
        seed: 777,
        gust_wave: 0.4,
    };
    let mut seq_target = None;
    for f in 0..=36 {
        let res = eval_wind_pose(&mesh, &make_sample(f), &[]);
        if f == 24 {
            seq_target = Some(res);
        }
    }
    let alone = eval_wind_pose(&mesh, &make_sample(24), &[]);
    assert_eq!(alone, seq_target.unwrap());
}

#[test]
fn branch_lengths_are_kept_rigid_under_breeze_gust_and_storm() {
    let mesh = make_branch_tree_mesh(true);
    let rest_trunk_len = dist(mesh.corners[0].place, mesh.corners[2].place);
    let rest_bough_len = dist(mesh.corners[3].place, mesh.corners[4].place);
    let rest_twig_len = dist(mesh.corners[6].place, mesh.corners[7].place);
    let rest_leaf_len = dist(mesh.corners[9].place, mesh.corners[10].place);

    for &(speed, label) in &[(2.5, "breeze"), (10.0, "gust"), (20.0, "storm")] {
        for step in 0..10 {
            let sample = WindSample {
                velocity: [speed, speed * 0.25, 0.0],
                mean_velocity: [speed * 0.8, speed * 0.2, 0.0],
                time: step as f32 * 0.35,
                world_origin: [0.0; 3],
                seed: 123,
                gust_wave: 0.5,
            };
            let bent = eval_wind_pose(&mesh, &sample, &[]);

            // Trunk base stays rooted at ground.
            assert!(dist(bent.places[0], mesh.corners[0].place) < 1e-6);
            // Inextensible curved cantilever: chord length NEVER stretches past rest length, and
            // edge/chord lengths stay within physical bending bounds (zero rubber!).
            let trunk_chord = dist(bent.places[0], bent.places[2]);
            let bough_chord = dist(bent.places[3], bent.places[4]);
            let twig_chord = dist(bent.places[6], bent.places[7]);
            let leaf_len = dist(bent.places[9], bent.places[10]);
            assert!(
                trunk_chord <= rest_trunk_len + 1e-4 && (trunk_chord - rest_trunk_len).abs() < 0.03 * rest_trunk_len,
                "{label} t={step}: trunk stretched (chord={trunk_chord}, rest={rest_trunk_len})"
            );
            assert!(
                bough_chord <= rest_bough_len + 1e-4 && (bough_chord - rest_bough_len).abs() < 0.03 * rest_bough_len,
                "{label} t={step}: bough stretched (chord={bough_chord}, rest={rest_bough_len})"
            );
            assert!(
                twig_chord <= rest_twig_len + 1e-4 && (twig_chord - rest_twig_len).abs() < 0.03 * rest_twig_len,
                "{label} t={step}: twig stretched (chord={twig_chord}, rest={rest_twig_len})"
            );
            assert!(
                (leaf_len - rest_leaf_len).abs() < 5e-4,
                "{label} t={step}: leaf stretched by {}",
                (leaf_len - rest_leaf_len).abs()
            );

            // Joint collar continuity: twig base (6) stays welded to bough tip (4), leaf stalk (9) to twig tip (7)!
            assert!(dist(bent.places[6], bent.places[4]) < 1e-4, "{label}: twig detached from bough!");
            assert!(dist(bent.places[9], bent.places[7]) < 1e-4, "{label}: leaf detached from twig!");
        }
    }
}

#[test]
fn character_brushing_bends_grass_and_recovers() {
    let mut mesh = make_branch_tree_mesh(true);
    mesh.foliage.as_mut().unwrap().species.kind = PlantKind::Grass;
    let calm = WindSample {
        velocity: [0.0; 3],
        mean_velocity: [0.0; 3],
        time: 0.0,
        world_origin: [0.0; 3],
        seed: 1,
        gust_wave: 0.0,
    };
    let rest = eval_wind_pose(&mesh, &calm, &[]);
    let person_near = [BrushObstacle {
        center_radius: [-0.3, 0.0, 0.8, 0.8],
        velocity_strength: [1.0, 0.0, 0.0, 1.2],
    }];
    let brushed = eval_wind_pose(&mesh, &calm, &person_near);
    // Crown tip pushed away (+X) when person stands at x = -0.3.
    assert!(
        brushed.places[2][0] > rest.places[2][0] + 0.05,
        "grass did not bend away from brushing person: {:?} vs {:?}",
        brushed.places[2],
        rest.places[2]
    );
    // Person walks far away -> grass recovers bit-identically!
    let person_gone = [BrushObstacle {
        center_radius: [15.0, 0.0, 0.8, 0.8],
        velocity_strength: [1.0, 0.0, 0.0, 1.2],
    }];
    let recovered = eval_wind_pose(&mesh, &calm, &person_gone);
    assert_eq!(recovered.places, rest.places);
}

#[test]
fn bake_from_bones_preserves_sways_and_hangs_roles() {
    let mut mesh = make_branch_tree_mesh(false);
    let nodes = vec![
        BoneNode { name: "trunk".into(), parent: None, translation: [0.0, 0.0, 0.0], rotation: [0.0, 0.0, 0.0, 1.0], scale: [1.0; 3], matrix: None },
        BoneNode { name: "weeping_bough".into(), parent: Some(0), translation: [0.0, 0.0, 2.0], rotation: [0.0, 0.0, 0.0, 1.0], scale: [1.0; 3], matrix: None },
    ];
    let joints = vec![
        Joint { name: "trunk".into(), node: 0, inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]] },
        Joint { name: "weeping_bough".into(), node: 1, inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -2.0]] },
    ];
    let weights: Vec<SkinWeight> = mesh
        .corners
        .iter()
        .enumerate()
        .map(|(i, _)| SkinWeight {
            joints: [if i < 3 { 0 } else { 1 }, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        })
        .collect();
    let skel = Skeleton {
        nodes,
        joints,
        rest_places: mesh.corners.iter().map(|c| c.place).collect(),
        rest_normals: mesh.corners.iter().map(|c| c.normal).collect(),
        weights,
        clips: Vec::new(),
        skin_mode: Default::default(),
    };
    let meta = BonesWindMeta {
        schema: "rendom.bones/1".into(),
        joints: vec![
            BoneJointWind { radius_m: 0.20, stiffness: None, damping: 0.35, level: 0, phase: 0.1, flutter: 0.0, drag: 1.0 },
            BoneJointWind { radius_m: 0.05, stiffness: None, damping: 0.25, level: 1, phase: 0.6, flutter: 0.4, drag: 1.2 },
        ],
        chains: vec![
            BoneChainWind { name: "trunk".into(), roles: vec!["sways".into()], joints: vec![0], level: 0, phase: 0.1 },
            BoneChainWind { name: "weeping".into(), roles: vec!["hangs".into()], joints: vec![1], level: 1, phase: 0.6 },
        ],
        sockets: Vec::new(),
    };
    let baked = bake_from_skeleton(&mesh, &skel, Some(&meta), FoliageSpecies::default());
    assert_eq!(baked.branches.len(), 2);
    assert_eq!(baked.branches[0].role, WindRole::Sways);
    assert_eq!(baked.branches[1].role, WindRole::Hangs);
    assert!(baked.branches[0].stiffness > baked.branches[1].stiffness, "Murray r^4 stiffness failed");
    mesh.foliage = Some(baked);
    let sample = WindSample {
        velocity: [6.0, 0.0, 0.0],
        mean_velocity: [5.0, 0.0, 0.0],
        time: 1.0,
        world_origin: [0.0; 3],
        seed: 5,
        gust_wave: 0.2,
    };
    let bent = eval_wind_pose(&mesh, &sample, &[]);
    assert!(dist(bent.places[4], mesh.corners[4].place) > 0.01);
}

#[test]
fn a_file_says_by_its_description_whether_wind_moves_it() {
    let folder = tempfile::tempdir().unwrap();
    let mapped = r#"{"asset":{"version":"2.0","extras":{"rendom":{"foliage":{"schema":"rendom.foliage/1"}}}}}"#;
    let still = r#"{"asset":{"version":"2.0"}}"#;
    for (text, sways) in [(mapped, true), (still, false)] {
        let plain = folder.path().join("plant.gltf");
        std::fs::write(&plain, text).unwrap();
        assert_eq!(rendom_mesh::carries_wind_map(&plain), sways);
        let mut packed = b"glTF".to_vec();
        packed.extend([2, 0, 0, 0, 0, 0, 0, 0]);
        packed.extend((text.len() as u32).to_le_bytes());
        packed.extend(b"JSON");
        packed.extend(text.as_bytes());
        let packed_file = folder.path().join("plant.glb");
        std::fs::write(&packed_file, packed).unwrap();
        assert_eq!(rendom_mesh::carries_wind_map(&packed_file), sways);
    }
    assert!(!rendom_mesh::carries_wind_map(&folder.path().join("gone.glb")));
}
