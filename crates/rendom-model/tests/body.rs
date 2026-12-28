//! Focused tests of the general skeleton-and-volumes living body builder:
//! - closed manifold skin
//! - zero stars after retopology
//! - bone weights strictly summing to 1.0
//! - skinned GLB round-trip via `rendom_mesh::Mesh::read`
//! - generality across species (both quadruped and bird!)

use rendom_mesh::Mesh;
use rendom_model::body::BodySpec;
use rendom_model::{
    BodyOptions, BooleanMode, JointSpec, Symmetry, VolumeKind, VolumeSpec, build_body, check,
    judge_model, triangle_quality, write_skinned_glb,
};

fn mini_bird_spec() -> BodySpec {
    BodySpec {
        name: "bird".into(),
        symmetry: Symmetry::X,
        cell_m: 0.012,
        ground_z: Some(0.0),
        ground_bevel_m: Some(0.002),
        joints: vec![
            JointSpec {
                name: "pelvis".into(),
                parent: None,
                at: [0.0, 0.03, 0.14],
                radius: 0.038,
                parent_radius: None,
                aspect: Some([0.85, 1.1]),
                smooth_m: Some(0.02),
                density: Some(1.0),
                capsule: true,
                spline: false,
                mirror: false,
            },
            JointSpec {
                name: "chest".into(),
                parent: Some("pelvis".into()),
                at: [0.0, -0.05, 0.16],
                radius: 0.042,
                parent_radius: None,
                aspect: Some([0.85, 1.1]),
                smooth_m: Some(0.022),
                density: Some(1.0),
                capsule: true,
                spline: false,
                mirror: false,
            },
            JointSpec {
                name: "head".into(),
                parent: Some("chest".into()),
                at: [0.0, -0.09, 0.23],
                radius: 0.026,
                parent_radius: Some(0.020),
                aspect: None,
                smooth_m: Some(0.014),
                density: Some(0.6),
                capsule: true,
                spline: false,
                mirror: false,
            },
            JointSpec {
                name: "beak".into(),
                parent: Some("head".into()),
                at: [0.0, -0.145, 0.228],
                radius: 0.005,
                parent_radius: Some(0.012),
                aspect: None,
                smooth_m: Some(0.005),
                density: Some(0.5),
                capsule: true,
                spline: false,
                mirror: false,
            },
            JointSpec {
                name: "wing_mid".into(),
                parent: Some("chest".into()),
                at: [0.075, -0.02, 0.17],
                radius: 0.014,
                parent_radius: Some(0.022),
                aspect: Some([0.5, 1.3]),
                smooth_m: Some(0.014),
                density: Some(0.85),
                capsule: true,
                spline: false,
                mirror: true,
            },
            JointSpec {
                name: "wing_tip".into(),
                parent: Some("wing_mid".into()),
                at: [0.15, 0.02, 0.16],
                radius: 0.008,
                parent_radius: Some(0.014),
                aspect: Some([0.45, 1.3]),
                smooth_m: Some(0.010),
                density: Some(0.85),
                capsule: true,
                spline: false,
                mirror: true,
            },
            JointSpec {
                name: "tail".into(),
                parent: Some("pelvis".into()),
                at: [0.0, 0.13, 0.12],
                radius: 0.014,
                parent_radius: Some(0.022),
                aspect: Some([1.5, 0.45]),
                smooth_m: Some(0.014),
                density: Some(0.9),
                capsule: true,
                spline: false,
                mirror: false,
            },
            JointSpec {
                name: "foot".into(),
                parent: Some("pelvis".into()),
                at: [0.025, 0.01, 0.01],
                radius: 0.009,
                parent_radius: Some(0.014),
                aspect: None,
                smooth_m: Some(0.008),
                density: Some(0.7),
                capsule: true,
                spline: false,
                mirror: true,
            },
        ],
        volumes: vec![VolumeSpec {
            name: "breast".into(),
            bone: "chest".into(),
            kind: VolumeKind::Ellipsoid,
            mode: BooleanMode::Add,
            at: Some([0.0, -0.055, 0.155]),
            offset: None,
            to: None,
            to_offset: None,
            size: [0.044, 0.055, 0.045],
            radius_a: None,
            radius_b: None,
            rotate_deg: [0.0; 3],
            smooth_m: 0.020,
            mirror: false,
            fur_only: false,
        }],
        eyes: vec![],
        whiskers: vec![],
        coat: None,
        motions: vec![],
    }
}

#[test]
fn bird_spec_builds_closed_star_free_rigged_glb() {
    let spec = mini_bird_spec();
    let opts = BodyOptions {
        cell_m: Some(0.012),
        target_triangles: Some(1800),
        far_triangles: None,
        remesh_passes: 5,
        enable_fur_tufts: false,
        include_parts: false,
        include_coat: false,
        include_motions: false,
        atlas_size: 256,
    };
    let built = build_body(&spec, &opts).expect("bird body builds");
    assert_eq!(built.resolved.joints.len(), 11, "3 mirrored joints expand +3 -> 11");
    assert!(built.report.near_closed, "bird skin must be closed manifold");
    assert_eq!(built.report.near_stars, 0, "bird skin must have zero stars");
    assert!(
        built.report.near_weight_max_err < 1e-4,
        "weights must sum to 1.0, got err {}",
        built.report.near_weight_max_err
    );

    // Round-trip write & read via `rendom_mesh::Mesh::read` + `judge_model`.
    let dir = tempfile::tempdir().expect("tempdir");
    let glb_path = dir.path().join("bird.glb");
    write_skinned_glb(&glb_path, &built.near).expect("write skinned glb");
    let reloaded = Mesh::read(&glb_path).expect("reload skinned glb");
    let skel = reloaded.skeleton.as_ref().expect("reloaded glb carries skeleton");
    assert_eq!(skel.joints.len(), 11);

    // Verify rest pose skinning matrices are identity.
    for (ji, b) in skel.rest_bones().iter().enumerate() {
        let err = (b[0][0] - 1.0)
            .abs()
            .max((b[1][1] - 1.0).abs())
            .max((b[2][2] - 1.0).abs())
            .max(b[0][3].abs())
            .max(b[1][3].abs())
            .max(b[2][3].abs());
        assert!(err < 1e-4, "joint {ji} rest bone not identity: {b:?}");
    }

    // Verify every vertex weight sums to 1.0 after glTF round-trip.
    for (vi, w) in skel.weights.iter().enumerate() {
        let s: f32 = w.weights.iter().sum();
        assert!((s - 1.0).abs() < 1e-4, "vertex {vi} weight sum = {s}");
    }

    // Verify `judge_model` accepts the rigged living form.
    let rep = check(&reloaded, 256);
    let qual = triangle_quality(&reloaded, None).expect("quality");
    let verdict = judge_model(&reloaded, &rep, &qual, false);
    assert!(
        verdict.accepted,
        "model check verdict rejected bird: {:?}",
        verdict.reasons
    );
}

#[test]
fn cat_sit_and_walk_paws_do_not_slide() {
    let spec_path = std::path::Path::new("B:/rendom-lane-results/model/cat/cat.body.json");
    if !spec_path.exists() {
        return;
    }
    let spec = rendom_model::read_body_spec(spec_path).expect("read cat.body.json");
    let resolved = spec.resolve().expect("resolve cat spec");
    let clips = rendom_model::body::motion::build_motions(&resolved);
    let sit = clips.iter().find(|c| c.name == "sit").expect("sit clip");
    let walk = clips.iter().find(|c| c.name == "walk").expect("walk clip");

    // Build minimal skeleton to evaluate exact animated joint world positions.
    let mut nodes = Vec::new();
    let mut joints = Vec::new();
    for (i, j) in resolved.joints.iter().enumerate() {
        let t = match j.parent {
            Some(p) => [
                j.at[0] - resolved.joints[p].at[0],
                j.at[1] - resolved.joints[p].at[1],
                j.at[2] - resolved.joints[p].at[2],
            ],
            None => j.at,
        };
        nodes.push(rendom_mesh::BoneNode {
            name: j.name.clone(),
            parent: j.parent.map(|p| p as u32),
            translation: t,
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        });
        joints.push(rendom_mesh::Joint {
            name: j.name.clone(),
            node: i as u32,
            inverse_bind: [
                [1.0, 0.0, 0.0, -j.at[0]],
                [0.0, 1.0, 0.0, -j.at[1]],
                [0.0, 0.0, 1.0, -j.at[2]],
            ],
        });
    }
    let skel = rendom_mesh::Skeleton {
        nodes,
        joints,
        rest_places: Vec::new(),
        rest_normals: Vec::new(),
        weights: Vec::new(),
        clips: vec![sit.clone(), walk.clone()],
        skin_mode: Default::default(),
    };

    let joint_world = |clip_i: usize, t: f32, jname: &str| -> [f32; 3] {
        let ji = resolved.joint_index[jname];
        let p0 = resolved.joints[ji].at;
        let b = skel.bones_at(clip_i, t, true)[ji];
        [
            b[0][0] * p0[0] + b[0][1] * p0[1] + b[0][2] * p0[2] + b[0][3],
            b[1][0] * p0[0] + b[1][1] * p0[1] + b[1][2] * p0[2] + b[1][3],
            b[2][0] * p0[0] + b[2][1] * p0[1] + b[2][2] * p0[2] + b[2][3],
        ]
    };

    // 1. Sit: all 4 paws stay planted at rest Z (within 1.5 mm) and stationary in XY (< 0.5 mm).
    for pname in ["paw_F_L", "paw_F_R", "paw_B_L", "paw_B_R"] {
        let rest_z = resolved.joints[resolved.joint_index[pname]].at[2];
        let p0 = joint_world(0, 0.0, pname);
        for k in 0..=40 {
            let t = 4.0 * (k as f32 / 40.0);
            let p = joint_world(0, t, pname);
            let dz = (p[2] - rest_z).abs();
            let dxy = ((p[0] - p0[0]).powi(2) + (p[1] - p0[1]).powi(2)).sqrt();
            assert!(
                dz < 0.0015,
                "sit {pname} at t={t:.2} lifted/sank by {:.2} mm (z={:.4}, rest={:.4})",
                dz * 1000.0,
                p[2],
                rest_z
            );
            assert!(
                dxy < 0.0005,
                "sit {pname} at t={t:.2} slid by {:.2} mm",
                dxy * 1000.0
            );
        }
    }

    // 2. Walk forward: during mid-stance of each paw, consecutive frames have < 1.0 mm horizontal slide and < 1.5 mm Z error.
    let cycle_s = 1.15f32;
    for (pname, offset) in [
        ("paw_B_L", 0.00f32),
        ("paw_F_L", 0.25f32),
        ("paw_B_R", 0.50f32),
        ("paw_F_R", 0.75f32),
    ] {
        let rest_z = resolved.joints[resolved.joint_index[pname]].at[2];
        // Sample safely inside stance [0.05..0.63] of cycle 1.
        let mut prev: Option<[f32; 3]> = None;
        for step in 0..10 {
            let u = 0.08 + 0.52 * (step as f32 / 9.0);
            let t = (offset + u) * cycle_s;
            let p = joint_world(1, t, pname);
            let dz = (p[2] - rest_z).abs();
            assert!(
                dz < 0.0015,
                "walk {pname} stance Z error {:.2} mm at t={t:.2}",
                dz * 1000.0
            );
            if let Some(q) = prev {
                let slide = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
                assert!(
                    slide < 0.001,
                    "walk {pname} slid {:.2} mm during stance at t={t:.2}",
                    slide * 1000.0
                );
            }
            prev = Some(p);
        }
    }
}
