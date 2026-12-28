//! Pure-Rust skeletal animation retargeting tests:
//! - Canonical 17-chain 78-bone humanoid contract detection + finger mapping
//! - Legacy 45-bone subset -> 78-bone contract target (extra bones held at bind)
//! - Name-based auto-mapping (45 -> 15, 45 -> 7, Mixamo -> 15) + JSON override
//! - A-pose vs T-pose rest alignment and bent-arm rest alignment without twist
//! - Root/pelvis hip-height scaling + foot plant locking (skate <= 2 mm) + hand IK (<= 5 mm)
//! - Bit-identical GLB clip baking and bake-vs-live matrix agreement (<= 1e-5)
//! - Gated real-rig benchmark (`RENDOM_BENCH_RETARGET_DIR`, skipped when unset)

use rendom_core::math::{Turn, UPRIGHT, Vec3, dot, sub, turn_around};
use rendom_mesh::{
    BoneMatrix, BoneNode, CANONICAL_CHAINS, Channel, Clip, HandIkConfig, HandIkMode, HandSolver,
    Interpolation, Joint, Mesh, RetargetIkConfig, RetargetMap, RetargetSession,
    Skeleton, Track, bake_clip_to_glb, invert_rigid, matches_canonical_contract, max_bone_diff,
};
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

fn pos(m: &BoneMatrix) -> Vec3 {
    [m[0][3], m[1][3], m[2][3]]
}

fn dist(a: Vec3, b: Vec3) -> f32 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

#[test]
fn joint_table_recovers_own_pose_and_single_sample() {
    use rendom_mesh::retarget::joints::{JointMap, JointTable, bake};
    let mut base = node("base", None, [0.0, 0.0, 0.0], UPRIGHT);
    base.matrix = Some([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    let rig = build_skeleton_from_nodes(vec![
        base,
        node("forward", Some(0), [0.0, 1.0, 0.0], UPRIGHT),
        node("up", Some(0), [0.0, 0.0, 1.0], UPRIGHT),
    ], vec![]);
    let glb = encode_skeleton_glb(&rig, Some("existing"));
    let pose = [[1.0, 2.0, 3.0], [0.0, 2.0, 3.0], [1.0, 2.0, 4.0]];
    let bake_row = |times: &[f64], positions: &[[[f64; 3]; 3]]| {
        let table: JointTable = serde_json::from_value(json!({
            "names": ["base", "forward", "up"], "parents": [null, 0, 0],
            "times": times, "people": [{"positions": positions}],
        })).unwrap();
        let (baked, metrics) = bake(&table, &rig, &glb, &JointMap::default(), 0, None, false, "joint_pose").unwrap();
        assert!(metrics.max_joint_error_mm < 0.01, "{metrics:?}");
        let mesh = Mesh::of(&rendom_mesh::Bytes {
            name: "joint_pose.glb".into(), file: baked, beside: BTreeMap::new(),
        }).unwrap();
        let skeleton = mesh.skeleton.unwrap();
        assert!(skeleton.nodes[0].matrix.is_none(), "animated GLB nodes use TRS");
        assert!(skeleton.clip_index("existing").is_some());
        skeleton.bones_at(skeleton.clip_index("joint_pose").unwrap(), 0.0, false)
    };
    let row = bake_row(&[0.0, 0.1], &[pose, pose]);
    let single = bake_row(&[0.0], &[pose]);
    assert_eq!(row, single);
    assert!(dist(pos(&single[0]), [1.0, 2.0, 3.0]) < 0.00001);
    assert!(dist([single[0][0][1], single[0][1][1], single[0][2][1]], [-1.0, 0.0, 0.0]) < 0.00001);
}

#[test]
fn joint_table_pins_to_supplied_step_and_refuses_unknown_joint() {
    use rendom_mesh::retarget::joints::{JointMap, JointTable, bake};
    let rig = build_skeleton_from_nodes(vec![
        node("hip", None, [0.0, 0.0, 0.9], UPRIGHT),
        node("knee", Some(0), [0.0, 0.2, -0.4], UPRIGHT),
        node("ankle", Some(1), [0.0, -0.2, -0.4], UPRIGHT),
        node("toe", Some(2), [0.0, 0.16, -0.05], UPRIGHT),
    ], vec![]);
    let glb = encode_skeleton_glb(&rig, None);
    let pose = [[0.0, 0.0, 1.15], [0.0, 0.2, 0.75], [0.0, 0.0, 0.35], [0.0, 0.16, 0.30]];
    let table = |joint| serde_json::from_value::<JointTable>(json!({
        "names": ["hip", "knee", joint, "toe"], "parents": [null, 0, 1, 2],
        "times": [0.0, 0.05, 0.10],
        "people": [{"positions": [pose, pose, pose], "ground": [[0.25], [0.25], [0.25]]}],
        "feet": [{"chain": ["hip", "knee", joint], "contact": "toe", "contact_height": 0.05}],
    })).unwrap();
    let (_, metrics) = bake(&table("ankle"), &rig, &glb, &JointMap::default(), 0, None, true, "step").unwrap();
    assert_eq!(metrics.planted_samples, 3);
    assert!(metrics.max_foot_slide_mm < 0.01 && metrics.max_ground_error_mm < 0.01, "{metrics:?}");
    assert!(metrics.max_joint_error_mm < 0.01, "pinning the toe ball must not shift the ankle: {metrics:?}");
    let failure = bake(&table("unknown"), &rig, &glb, &JointMap::default(), 0, None, true, "step").unwrap_err();
    assert_eq!(failure.code, "retarget.unknown_bone");
}

#[test]
fn joint_table_sole_never_below_step() {
    use rendom_mesh::retarget::joints::{GroundBox, GroundSurface, JointMap, JointTable, bake_with_ground};
    let mut rig = build_skeleton_from_nodes(vec![
        node("hip", None, [0.0, 0.0, 0.9], UPRIGHT),
        node("knee", Some(0), [0.0, 0.16, -0.4], UPRIGHT),
        node("ankle", Some(1), [0.0, -0.16, -0.4], UPRIGHT),
        node("toe", Some(2), [0.0, 0.14, -0.05], UPRIGHT),
    ], vec![]);
    // Attach skinned sole vertices under both ankle (heel) and toe.
    let rest_w = rig.node_worlds_with_ik(None, 0.0, false, &[]);
    let ankle_p = pos(&rest_w[2]);
    for &(joint, dy) in &[(2u16, -0.05f32), (2u16, 0.04), (3u16, 0.12), (3u16, 0.16)] {
        rig.rest_places.push([ankle_p[0], ankle_p[1] + dy, 0.0]);
        rig.rest_normals.push([0.0, 0.0, -1.0]);
        rig.weights.push(rendom_mesh::SkinWeight {
            joints: [joint, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
    }
    let glb = encode_skeleton_glb(&rig, None);
    // Stair tread at z = 0.25 covering y in [-0.5, 0.5].
    let ground = GroundSurface {
        boxes: vec![GroundBox::aabb([-1.0, -0.5, 0.0], [1.0, 0.5, 0.25])],
    };
    // Source dips 6 cm below the 0.25 tread at the middle landing frames (frames 2..=4).
    let dips = [0.05, 0.0, -0.06, -0.06, -0.04, 0.0];
    let times: Vec<f64> = (0..dips.len()).map(|i| i as f64 / 24.0).collect();
    let positions: Vec<[[f64; 3]; 4]> = dips.iter().map(|&dz| {
        let base_z = 0.25 + dz;
        [
            [0.0, 0.0, base_z + 0.85],
            [0.0, 0.16, base_z + 0.45],
            [0.0, 0.0, base_z + 0.10],
            [0.0, 0.14, base_z + 0.05],
        ]
    }).collect();
    let table: JointTable = serde_json::from_value(json!({
        "names": ["hip", "knee", "ankle", "toe"],
        "parents": [null, 0, 1, 2],
        "times": times,
        "people": [{"positions": positions}],
        "feet": [{"chain": ["hip", "knee", "ankle"], "contact": "toe", "contact_height": 0.05}],
    })).unwrap();

    // Without scene ground surface, the source dip drives the sole below 0.25.
    let (raw_bytes, _) = bake_with_ground(&table, &rig, &glb, &JointMap::default(), 0, None, false, None, "raw").unwrap();
    let raw_skel = Mesh::of(&rendom_mesh::Bytes {
        name: "raw.glb".into(), file: raw_bytes, beside: BTreeMap::new(),
    }).unwrap().skeleton.unwrap();
    let raw_clip = raw_skel.clip_index("raw").unwrap();
    let raw_min_z = (0..dips.len()).map(|f| {
        let w = raw_skel.node_worlds_with_ik(Some(raw_clip), f as f32 / 24.0, false, &[]);
        pos(&w[3])[2] - 0.05
    }).fold(f32::INFINITY, f32::min);
    assert!(raw_min_z < 0.21, "control case should dip below the 0.25 tread, got {raw_min_z}");

    // With scene ground surface, sole never penetrates the 0.25 tread and landing is absorbed in knee/hip.
    let (baked, metrics) = bake_with_ground(&table, &rig, &glb, &JointMap::default(), 0, None, true, Some(&ground), "grounded").unwrap();
    assert!(
        metrics.max_ground_penetration_mm < 0.1,
        "sole penetrated stair tread: {metrics:?}"
    );
    let baked_skel = Mesh::of(&rendom_mesh::Bytes {
        name: "grounded.glb".into(), file: baked, beside: BTreeMap::new(),
    }).unwrap().skeleton.unwrap();
    let clip = baked_skel.clip_index("grounded").unwrap();
    for f in 0..dips.len() {
        let bones = baked_skel.bones_at(clip, f as f32 / 24.0, false);
        let skinned = rig.skin(&bones);
        let min_sole = skinned.places.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        assert!(
            min_sole >= 0.249,
            "frame {f}: skinned sole vertex dipped below 0.25 tread: {min_sole}"
        );
    }
}

#[test]
fn joint_table_planted_foot_does_not_slide_and_converts_ground_slide_to_step() {
    use rendom_mesh::retarget::joints::{GroundBox, GroundSurface, JointMap, JointTable, bake_with_ground};
    let mut rig = build_skeleton_from_nodes(vec![
        node("pelvis", None, [0.0, 0.0, 0.90], UPRIGHT),
        node("thigh_L", Some(0), [-0.10, 0.0, 0.0], UPRIGHT),
        node("shin_L", Some(1), [0.0, 0.12, -0.40], UPRIGHT),
        node("foot_L", Some(2), [0.0, -0.12, -0.40], UPRIGHT),
        node("toe_L", Some(3), [0.0, 0.14, -0.05], UPRIGHT),
        node("thigh_R", Some(0), [0.10, 0.0, 0.0], UPRIGHT),
        node("shin_R", Some(5), [0.0, 0.12, -0.40], UPRIGHT),
        node("foot_R", Some(6), [0.0, -0.12, -0.40], UPRIGHT),
        node("toe_R", Some(7), [0.0, 0.14, -0.05], UPRIGHT),
    ], vec![]);
    let rest_w = rig.node_worlds_with_ik(None, 0.0, false, &[]);
    for &(ankle, toe) in &[(3usize, 4usize), (7, 8)] {
        let p = pos(&rest_w[ankle]);
        for &(j, dy) in &[(ankle as u16, -0.04f32), (toe as u16, 0.14)] {
            rig.rest_places.push([p[0], p[1] + dy, 0.0]);
            rig.rest_normals.push([0.0, 0.0, -1.0]);
            rig.weights.push(rendom_mesh::SkinWeight {
                joints: [j, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }
    let glb = encode_skeleton_glb(&rig, None);
    let ground = GroundSurface {
        boxes: vec![GroundBox::aabb([-2.0, -2.0, -0.2], [2.0, 2.0, 0.0])],
    };
    // 14 frames at 24 fps:
    // frames 0..=2: left foot planted at x = -0.30, right foot airborne at z = 0.16
    // frames 3..=8: left foot slides 22 cm flush across the floor (-0.30 -> -0.08) at z = 0.01
    // frames 9..=13: left foot planted at x = -0.08
    let xs = [-0.30, -0.30, -0.30, -0.26, -0.22, -0.18, -0.14, -0.10, -0.08, -0.08, -0.08, -0.08, -0.08, -0.08];
    let times: Vec<f64> = (0..xs.len()).map(|i| i as f64 / 24.0).collect();
    let positions: Vec<[[f64; 3]; 9]> = xs.iter().enumerate().map(|(f, &lx)| {
        let px = lx + 0.12;
        let rz = if (1..=6).contains(&f) { 0.16 } else { 0.0 };
        [
            [px, 0.0, 0.88],
            [px - 0.10, 0.0, 0.88],
            [lx, 0.12, 0.49],
            [lx, 0.0, 0.105],
            [lx, 0.14, 0.055],
            [px + 0.10, 0.0, 0.88],
            [px + 0.10, 0.12, 0.48 + rz],
            [px + 0.10, 0.0, 0.10 + rz],
            [px + 0.10, 0.14, 0.05 + rz],
        ]
    }).collect();
    let table: JointTable = serde_json::from_value(json!({
        "names": ["pelvis", "thigh_L", "shin_L", "foot_L", "toe_L", "thigh_R", "shin_R", "foot_R", "toe_R"],
        "parents": [null, 0, 1, 2, 3, 0, 5, 6, 7],
        "times": times,
        "people": [{"positions": positions}],
        "feet": [
            {"chain": ["thigh_L", "shin_L", "foot_L"], "contact": "toe_L", "contact_height": 0.05},
            {"chain": ["thigh_R", "shin_R", "foot_R"], "contact": "toe_R", "contact_height": 0.05}
        ],
    })).unwrap();

    let (baked, metrics) = bake_with_ground(&table, &rig, &glb, &JointMap::default(), 0, None, true, Some(&ground), "step").unwrap();
    assert!(
        metrics.converted_slide_steps >= 1,
        "expected ground slide to be converted into a lifted step: {metrics:?}"
    );
    assert!(
        metrics.max_foot_slide_mm < 0.1,
        "planted foot slid: {metrics:?}"
    );
    assert!(
        metrics.max_ground_penetration_mm < 0.1,
        "step penetrated ground: {metrics:?}"
    );
    let baked_skel = Mesh::of(&rendom_mesh::Bytes {
        name: "step.glb".into(), file: baked, beside: BTreeMap::new(),
    }).unwrap().skeleton.unwrap();
    let clip = baked_skel.clip_index("step").unwrap();
    let peak_toe_l_z = (0..xs.len()).map(|f| {
        let w = baked_skel.node_worlds_with_ik(Some(clip), f as f32 / 24.0, false, &[]);
        pos(&w[4])[2]
    }).fold(0.0f32, f32::max);
    assert!(
        peak_toe_l_z > 0.085,
        "converted step must lift the sliding foot clearly off the ground, peak toe_L z={peak_toe_l_z}"
    );
}

fn build_skeleton_from_nodes(nodes: Vec<BoneNode>, clips: Vec<Clip>) -> Skeleton {
    let mut skel = Skeleton {
        nodes: nodes.clone(),
        joints: Vec::new(),
        rest_places: Vec::new(),
        rest_normals: Vec::new(),
        weights: Vec::new(),
        clips,
        skin_mode: Default::default(),
    };
    let rest_w = skel.node_worlds_with_ik(None, 0.0, true, &[]);
    skel.joints = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| Joint {
            name: n.name.clone(),
            node: i as u32,
            inverse_bind: invert_rigid(&rest_w[i]),
        })
        .collect();
    skel
}

fn node(name: &str, parent: Option<u32>, translation: Vec3, rotation: Turn) -> BoneNode {
    BoneNode {
        name: name.to_owned(),
        parent,
        translation,
        rotation,
        scale: [1.0; 3],
        matrix: None,
    }
}

/// Builds a synthetic 78-bone canonical humanoid rig (17 canonical chains + 26 accessory bones).
fn synthetic_78_bone_rig(hip_h: f32, t_pose_arms: bool) -> Skeleton {
    let arm_rot_l = if t_pose_arms {
        turn_around([0.0, 1.0, 0.0], -std::f32::consts::FRAC_PI_2)
    } else {
        turn_around([0.0, 1.0, 0.0], -0.4)
    };
    let arm_rot_r = if t_pose_arms {
        turn_around([0.0, 1.0, 0.0], std::f32::consts::FRAC_PI_2)
    } else {
        turn_around([0.0, 1.0, 0.0], 0.4)
    };
    let leg = (hip_h - 0.08).max(0.2);
    let mut nodes = vec![
        node("root", None, [0.0, 0.0, 0.0], UPRIGHT),                         // 0
        node("pelvis", Some(0), [0.0, 0.0, hip_h], UPRIGHT),                  // 1
        node("spine_mid", Some(1), [0.0, 0.0, 0.18 * hip_h], UPRIGHT),        // 2
        node("chest", Some(2), [0.0, 0.0, 0.28 * hip_h], UPRIGHT),            // 3
        node("neck", Some(3), [0.0, 0.0, 0.08 * hip_h], UPRIGHT),             // 4
        node("head", Some(4), [0.0, 0.0, 0.18 * hip_h], UPRIGHT),             // 5
        node("thigh_L", Some(1), [-0.08 * hip_h, 0.0, 0.0], UPRIGHT),         // 6
        node("shin_L", Some(6), [0.0, 0.0, -0.5 * leg], UPRIGHT),             // 7
        node("foot_L", Some(7), [0.0, 0.0, -0.5 * leg], UPRIGHT),             // 8
        node("toe_L", Some(8), [0.0, 0.10 * hip_h, -0.05 * hip_h], UPRIGHT),  // 9
        node("thigh_R", Some(1), [0.08 * hip_h, 0.0, 0.0], UPRIGHT),          // 10
        node("shin_R", Some(10), [0.0, 0.0, -0.5 * leg], UPRIGHT),            // 11
        node("foot_R", Some(11), [0.0, 0.0, -0.5 * leg], UPRIGHT),            // 12
        node("toe_R", Some(12), [0.0, 0.10 * hip_h, -0.05 * hip_h], UPRIGHT), // 13
        node("clavicle_L", Some(3), [-0.06 * hip_h, 0.0, 0.0], UPRIGHT),      // 14
        node("upper_arm_L", Some(14), [-0.10 * hip_h, 0.0, 0.0], arm_rot_l),  // 15
        node("forearm_L", Some(15), [0.0, 0.0, -0.28 * hip_h], UPRIGHT),      // 16
        node("hand_L", Some(16), [0.0, 0.0, -0.25 * hip_h], UPRIGHT),         // 17
        node("clavicle_R", Some(3), [0.06 * hip_h, 0.0, 0.0], UPRIGHT),       // 18
        node("upper_arm_R", Some(18), [0.10 * hip_h, 0.0, 0.0], arm_rot_r),   // 19
        node("forearm_R", Some(19), [0.0, 0.0, -0.28 * hip_h], UPRIGHT),      // 20
        node("hand_R", Some(20), [0.0, 0.0, -0.25 * hip_h], UPRIGHT),         // 21
    ];
    // 30 finger joints (5 fingers x 3 phalanges x 2 sides).
    for (side, hand_idx, sign) in [("L", 17u32, -1.0f32), ("R", 21u32, 1.0f32)] {
        for (fi, fname) in ["thumb", "index", "middle", "ring", "pinky"].iter().enumerate() {
            let mut parent = hand_idx;
            for seg in 1..=3 {
                let idx = nodes.len() as u32;
                let off = if seg == 1 {
                    [sign * 0.01 * (fi as f32 - 2.0), 0.0, -0.04 * hip_h]
                } else {
                    [0.0, 0.0, -0.025 * hip_h]
                };
                nodes.push(node(&format!("{fname}_{seg:02}_{side}"), Some(parent), off, UPRIGHT));
                parent = idx;
            }
        }
    }
    // 26 extra accessory bones -> 78 total joints!
    for i in 0..26 {
        nodes.push(node(&format!("cloth_{i:02}"), Some(1), [0.0, -0.1, -0.05 * (i as f32 % 4.0)], UPRIGHT));
    }
    assert_eq!(nodes.len(), 78);

    // Clip with root motion, pelvis bob, step + plant, arm raise, and finger curl.
    let clip = Clip {
        name: "walk_curl".into(),
        duration: 1.0,
        channels: vec![
            Channel {
                node: 0, // root
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Translation(vec![[0.0, 0.0, 0.0], [0.0, 0.20, 0.0], [0.0, 0.40, 0.0]]),
            },
            Channel {
                node: 1, // pelvis
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Translation(vec![[0.0, 0.0, hip_h], [0.0, 0.0, hip_h - 0.05], [0.0, 0.0, hip_h]]),
            },
            Channel {
                node: 6, // thigh_L
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![
                    UPRIGHT,
                    turn_around([1.0, 0.0, 0.0], 0.55),
                    UPRIGHT,
                ]),
            },
            Channel {
                node: 7, // shin_L
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![
                    UPRIGHT,
                    turn_around([1.0, 0.0, 0.0], -0.65),
                    UPRIGHT,
                ]),
            },
            Channel {
                node: 19, // upper_arm_R
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![
                    arm_rot_r,
                    turn_around([1.0, 0.0, 0.0], 1.2),
                    arm_rot_r,
                ]),
            },
            Channel {
                node: 25, // index_01_L
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![
                    UPRIGHT,
                    turn_around([1.0, 0.0, 0.0], 0.8),
                    UPRIGHT,
                ]),
            },
        ],
    };

    build_skeleton_from_nodes(nodes, vec![clip])
}

/// Builds a synthetic 45-bone legacy subset rig (no root, no clavicles, no fingers; 19 core + 26 cloth).
fn synthetic_45_bone_rig(hip_h: f32, t_pose_arms: bool) -> Skeleton {
    let arm_rot_l = if t_pose_arms {
        turn_around([0.0, 1.0, 0.0], -std::f32::consts::FRAC_PI_2)
    } else {
        turn_around([0.0, 1.0, 0.0], -0.45)
    };
    let arm_rot_r = if t_pose_arms {
        turn_around([0.0, 1.0, 0.0], std::f32::consts::FRAC_PI_2)
    } else {
        turn_around([0.0, 1.0, 0.0], 0.45)
    };
    let leg = (hip_h - 0.08).max(0.2);
    let mut nodes = vec![
        node("pelvis", None, [0.0, 0.0, hip_h], UPRIGHT),                      // 0
        node("spine_mid", Some(0), [0.0, 0.0, 0.18 * hip_h], UPRIGHT),         // 1
        node("chest", Some(1), [0.0, 0.0, 0.28 * hip_h], UPRIGHT),             // 2
        node("neck", Some(2), [0.0, 0.0, 0.08 * hip_h], UPRIGHT),              // 3
        node("head", Some(3), [0.0, 0.0, 0.18 * hip_h], UPRIGHT),              // 4
        node("thigh_L", Some(0), [-0.08 * hip_h, 0.0, 0.0], UPRIGHT),          // 5
        node("shin_L", Some(5), [0.0, 0.0, -0.5 * leg], UPRIGHT),              // 6
        node("foot_L", Some(6), [0.0, 0.0, -0.5 * leg], UPRIGHT),              // 7
        node("toe_L", Some(7), [0.0, 0.10 * hip_h, -0.05 * hip_h], UPRIGHT),   // 8
        node("thigh_R", Some(0), [0.08 * hip_h, 0.0, 0.0], UPRIGHT),           // 9
        node("shin_R", Some(9), [0.0, 0.0, -0.5 * leg], UPRIGHT),              // 10
        node("foot_R", Some(10), [0.0, 0.0, -0.5 * leg], UPRIGHT),             // 11
        node("toe_R", Some(11), [0.0, 0.10 * hip_h, -0.05 * hip_h], UPRIGHT),  // 12
        node("upper_arm_L", Some(2), [-0.16 * hip_h, 0.0, 0.0], arm_rot_l),    // 13
        node("forearm_L", Some(13), [0.0, 0.0, -0.28 * hip_h], UPRIGHT),       // 14
        node("hand_L", Some(14), [0.0, 0.0, -0.25 * hip_h], UPRIGHT),          // 15
        node("upper_arm_R", Some(2), [0.16 * hip_h, 0.0, 0.0], arm_rot_r),     // 16
        node("forearm_R", Some(16), [0.0, 0.0, -0.28 * hip_h], UPRIGHT),       // 17
        node("hand_R", Some(17), [0.0, 0.0, -0.25 * hip_h], UPRIGHT),          // 18
    ];
    for i in 0..26 {
        nodes.push(node(&format!("sk_cloth_{i:02}"), Some(0), [0.0, -0.1, -0.05], UPRIGHT));
    }
    assert_eq!(nodes.len(), 45);

    // Clip where right foot stays planted at ground, left foot steps up & plants, right arm raises!
    let clip = Clip {
        name: "step_raise".into(),
        duration: 1.0,
        channels: vec![
            Channel {
                node: 0, // pelvis
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.25, 0.5, 0.75, 1.0],
                values: Track::Translation(vec![
                    [0.0, 0.0, hip_h],
                    [0.0, 0.02, hip_h - 0.02],
                    [0.0, 0.02, hip_h - 0.02],
                    [0.0, 0.0, hip_h],
                    [0.0, 0.0, hip_h],
                ]),
            },
            Channel {
                node: 0, // pelvis yaw+pitch
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.25, 0.5, 0.75, 1.0],
                values: Track::Rotation(vec![
                    UPRIGHT,
                    turn_around([0.0, 0.0, 1.0], 0.15),
                    turn_around([0.0, 0.0, 1.0], 0.15),
                    UPRIGHT,
                    UPRIGHT,
                ]),
            },
            Channel {
                node: 1, // spine_mid
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![UPRIGHT, turn_around([1.0, 0.0, 0.0], 0.15), UPRIGHT]),
            },
            Channel {
                node: 2, // chest
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![UPRIGHT, turn_around([1.0, 0.0, 0.0], 0.15), UPRIGHT]),
            },
            Channel {
                node: 5, // thigh_L
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.25, 0.5, 0.75, 1.0],
                values: Track::Rotation(vec![
                    UPRIGHT,
                    turn_around([1.0, 0.0, 0.0], 0.5),
                    turn_around([1.0, 0.0, 0.0], 0.5),
                    UPRIGHT,
                    UPRIGHT,
                ]),
            },
            Channel {
                node: 6, // shin_L
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.25, 0.5, 0.75, 1.0],
                values: Track::Rotation(vec![
                    UPRIGHT,
                    turn_around([1.0, 0.0, 0.0], -0.6),
                    turn_around([1.0, 0.0, 0.0], -0.6),
                    UPRIGHT,
                    UPRIGHT,
                ]),
            },
            Channel {
                node: 16, // upper_arm_R: bring arm straight down along -Z at t=0.5!
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![arm_rot_r, UPRIGHT, arm_rot_r]),
            },
            Channel {
                node: 17, // forearm_R
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![UPRIGHT, turn_around([1.0, 0.0, 0.0], 0.7), UPRIGHT]),
            },
        ],
    };

    build_skeleton_from_nodes(nodes, vec![clip])
}

/// Builds a synthetic 15-bone shorter target rig (`hips`, `torso`, `head`, `uarm/farm/hand`, `thigh/shin/foot`).
fn synthetic_15_bone_rig(hip_h: f32) -> Skeleton {
    let leg = (hip_h - 0.06).max(0.2);
    let nodes = vec![
        node("hips", None, [0.0, 0.0, hip_h], UPRIGHT),                       // 0
        node("torso", Some(0), [0.0, 0.0, 0.12 * hip_h], UPRIGHT),            // 1
        node("head", Some(1), [0.0, 0.0, 0.75 * hip_h], UPRIGHT),             // 2
        node("uarm_L", Some(1), [-0.35 * hip_h, 0.0, 0.55 * hip_h], UPRIGHT), // 3 (straight down rest!)
        node("farm_L", Some(3), [0.0, 0.0, -0.40 * hip_h], UPRIGHT),          // 4
        node("hand_L", Some(4), [0.0, 0.0, -0.38 * hip_h], UPRIGHT),          // 5
        node("uarm_R", Some(1), [0.35 * hip_h, 0.0, 0.55 * hip_h], UPRIGHT),  // 6
        node("farm_R", Some(6), [0.0, 0.0, -0.40 * hip_h], UPRIGHT),          // 7
        node("hand_R", Some(7), [0.0, 0.0, -0.38 * hip_h], UPRIGHT),          // 8
        node("thigh_L", Some(0), [-0.18 * hip_h, 0.0, -0.05 * hip_h], UPRIGHT), // 9
        node("shin_L", Some(9), [0.0, 0.0, -0.46 * leg], UPRIGHT),            // 10
        node("foot_L", Some(10), [0.0, 0.0, -0.46 * leg], UPRIGHT),           // 11
        node("thigh_R", Some(0), [0.18 * hip_h, 0.0, -0.05 * hip_h], UPRIGHT), // 12
        node("shin_R", Some(12), [0.0, 0.0, -0.46 * leg], UPRIGHT),           // 13
        node("foot_R", Some(13), [0.0, 0.0, -0.46 * leg], UPRIGHT),           // 14
    ];
    assert_eq!(nodes.len(), 15);
    build_skeleton_from_nodes(nodes, Vec::new())
}

/// Builds a synthetic 7-bone seated target rig with pre-bent rest arms and NO legs or hands.
fn synthetic_7_bone_rig(hip_h: f32) -> Skeleton {
    let nodes = vec![
        node("pelvis", None, [0.0, 0.0, hip_h], UPRIGHT),                                                   // 0
        node("torso", Some(0), [0.0, 0.0, 0.08 * hip_h], UPRIGHT),                                          // 1
        node("head", Some(1), [0.0, 0.0, 0.85 * hip_h], UPRIGHT),                                           // 2
        node("uarm_L", Some(1), [-0.30 * hip_h, 0.0, 0.65 * hip_h], turn_around([1.0, 0.0, 0.0], 0.5)),     // 3
        node("farm_L", Some(3), [0.0, 0.0, -0.45 * hip_h], turn_around([1.0, 0.0, 0.0], 0.8)),              // 4
        node("uarm_R", Some(1), [0.30 * hip_h, 0.0, 0.65 * hip_h], turn_around([1.0, 0.0, 0.0], 0.6)),      // 5
        node("farm_R", Some(5), [0.0, 0.0, -0.45 * hip_h], turn_around([1.0, 0.0, 0.0], 0.85)),             // 6
    ];
    assert_eq!(nodes.len(), 7);
    build_skeleton_from_nodes(nodes, Vec::new())
}

/// Builds a minimal Mixamo-named rig to verify naming compatibility (`mixamorig:`, `Left/Right`, `UpLeg/Leg`).
fn synthetic_mixamo_rig() -> Skeleton {
    let nodes = vec![
        node("mixamorig:Hips", None, [0.0, 0.0, 0.95], UPRIGHT),
        node("mixamorig:Spine", Some(0), [0.0, 0.0, 0.15], UPRIGHT),
        node("mixamorig:Spine1", Some(1), [0.0, 0.0, 0.15], UPRIGHT),
        node("mixamorig:Spine2", Some(2), [0.0, 0.0, 0.15], UPRIGHT),
        node("mixamorig:Neck", Some(3), [0.0, 0.0, 0.10], UPRIGHT),
        node("mixamorig:Head", Some(4), [0.0, 0.0, 0.15], UPRIGHT),
        node("mixamorig:LeftShoulder", Some(3), [-0.08, 0.0, 0.0], UPRIGHT),
        node("mixamorig:LeftArm", Some(6), [-0.10, 0.0, 0.0], UPRIGHT),
        node("mixamorig:LeftForeArm", Some(7), [0.0, 0.0, -0.26], UPRIGHT),
        node("mixamorig:LeftHand", Some(8), [0.0, 0.0, -0.24], UPRIGHT),
        node("mixamorig:RightShoulder", Some(3), [0.08, 0.0, 0.0], UPRIGHT),
        node("mixamorig:RightArm", Some(10), [0.10, 0.0, 0.0], UPRIGHT),
        node("mixamorig:RightForeArm", Some(11), [0.0, 0.0, -0.26], UPRIGHT),
        node("mixamorig:RightHand", Some(12), [0.0, 0.0, -0.24], UPRIGHT),
        node("mixamorig:LeftUpLeg", Some(0), [-0.10, 0.0, 0.0], UPRIGHT),
        node("mixamorig:LeftLeg", Some(14), [0.0, 0.0, -0.43], UPRIGHT),
        node("mixamorig:LeftFoot", Some(15), [0.0, 0.0, -0.43], UPRIGHT),
        node("mixamorig:RightUpLeg", Some(0), [0.10, 0.0, 0.0], UPRIGHT),
        node("mixamorig:RightLeg", Some(17), [0.0, 0.0, -0.43], UPRIGHT),
        node("mixamorig:RightFoot", Some(18), [0.0, 0.0, -0.43], UPRIGHT),
    ];
    build_skeleton_from_nodes(nodes, Vec::new())
}

/// Encodes a `Skeleton` into a valid glTF 2.0 `.glb` with a simple skinned triangle mesh and optional extra clip.
fn encode_skeleton_glb(skel: &Skeleton, extra_clip: Option<&str>) -> Vec<u8> {
    let (mut data, mut views, mut accessors) = (Vec::<u8>::new(), Vec::new(), Vec::new());
    let mut add = |values: Vec<u8>, count: usize, kind: &str, number: u32, minmax: Option<([f32; 3], [f32; 3])>| {
        views.push(json!({"buffer": 0, "byteOffset": data.len(), "byteLength": values.len()}));
        data.extend(values);
        data.resize(data.len().next_multiple_of(4), 0);
        let mut acc = json!({"bufferView": views.len() - 1, "componentType": number, "count": count, "type": kind});
        if let Some((lo, hi)) = minmax {
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        accessors.push(acc);
        accessors.len() - 1
    };
    let floats = |all: &[f32]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let u16s = |all: &[u16]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

    let pos_acc = add(floats(&[-0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.0]), 3, "VEC3", 5126, Some(([-0.1, 0.0, 0.0], [0.1, 1.0, 0.0])));
    let nrm_acc = add(floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]), 3, "VEC3", 5126, None);
    let jnt_acc = add(u16s(&[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]), 3, "VEC4", 5123, None);
    let wgt_acc = add(floats(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), 3, "VEC4", 5126, None);
    let idx_acc = add(u16s(&[0, 1, 2]), 3, "SCALAR", 5123, None);

    // Convert engine inverse_bind back to glTF column-major 4x4: C_to_gltf * M * C_to_engine.
    let mut ibms = Vec::new();
    for j in &skel.joints {
        let b = j.inverse_bind;
        // Engine -> glTF: (x, y, z) -> (x, z, -y)
        let e = [
            [b[0][0], b[0][1], b[0][2], b[0][3]],
            [b[1][0], b[1][1], b[1][2], b[1][3]],
            [b[2][0], b[2][1], b[2][2], b[2][3]],
            [0.0f32, 0.0, 0.0, 1.0],
        ];
        // C_g (engine->gltf) row-major:
        // row0 = (1,0,0,0), row1 = (0,0,1,0), row2 = (0,-1,0,0), row3 = (0,0,0,1)
        // C_e (gltf->engine) row-major:
        // row0 = (1,0,0,0), row1 = (0,0,-1,0), row2 = (0,1,0,0), row3 = (0,0,0,1)
        let cg = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let ce = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut tmp = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                tmp[r][c] = (0..4).map(|k| cg[r][k] * e[k][c]).sum();
            }
        }
        let mut g = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                g[r][c] = (0..4).map(|k| tmp[r][k] * ce[k][c]).sum();
            }
        }
        for col in 0..4 {
            for row in 0..4 {
                ibms.push(g[row][col]);
            }
        }
    }
    let ibm_acc = add(floats(&ibms), skel.joints.len(), "MAT4", 5126, None);

    let mut children_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut roots = Vec::new();
    for (i, n) in skel.nodes.iter().enumerate() {
        match n.parent {
            Some(p) => children_map.entry(p as usize).or_default().push(i),
            None => roots.push(i),
        }
    }
    let mut jnodes = Vec::new();
    for (i, n) in skel.nodes.iter().enumerate() {
        let t = [n.translation[0], n.translation[2], -n.translation[1]];
        let r = [n.rotation[0], n.rotation[2], -n.rotation[1], n.rotation[3]];
        let mut obj = json!({
            "name": n.name,
            "translation": t,
            "rotation": r,
        });
        if let Some(matrix) = n.matrix {
            let axis = [0, 2, 1, 3];
            let sign = [1.0, 1.0, -1.0, 1.0];
            let gltf: Vec<_> = (0..4).flat_map(|c| (0..4).map(move |r| {
                matrix[axis[c]][axis[r]] * sign[c] * sign[r]
            })).collect();
            obj.as_object_mut().unwrap().remove("translation");
            obj.as_object_mut().unwrap().remove("rotation");
            obj["matrix"] = json!(gltf);
        }
        if let Some(ch) = children_map.get(&i) {
            obj["children"] = json!(ch);
        }
        jnodes.push(obj);
    }
    let mesh_node_idx = jnodes.len();
    jnodes.push(json!({"name": "mesh", "mesh": 0, "skin": 0}));
    roots.push(mesh_node_idx);

    let mut anims = Vec::new();
    if let Some(cname) = extra_clip {
        let t_acc = add(floats(&[0.0, 0.5]), 2, "SCALAR", 5126, None);
        let r_acc = add(floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 0.995]), 2, "VEC4", 5126, None);
        anims.push(json!({
            "name": cname,
            "samplers": [{"input": t_acc, "interpolation": "LINEAR", "output": r_acc}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]
        }));
    }

    let joint_indices: Vec<usize> = skel.joints.iter().map(|j| j.node as usize).collect();
    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": roots}],
        "nodes": jnodes,
        "skins": [{"joints": joint_indices, "inverseBindMatrices": ibm_acc}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc},
            "indices": idx_acc
        }]}],
        "animations": anims,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": data.len()}]
    });
    let mut text = serde_json::to_vec(&doc).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut file = b"glTF".to_vec();
    for n in [2u32, (28 + text.len() + data.len()) as u32, text.len() as u32] {
        file.extend(n.to_le_bytes());
    }
    file.extend(b"JSON");
    file.extend(text);
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(data);
    file
}

#[test]
fn canonical_78_bone_contract_maps_all_17_chains_and_fingers() {
    let src = synthetic_78_bone_rig(1.0, false);
    let tgt = synthetic_78_bone_rig(0.7, true);
    assert!(matches_canonical_contract(&src));
    assert!(matches_canonical_contract(&tgt));

    let map = RetargetMap::build(&src, &tgt, None).unwrap();
    assert!(map.source_canonical);
    assert!(map.target_canonical);
    assert_eq!(map.chains.len(), CANONICAL_CHAINS.len(), "all 17 canonical chains must pair");
    assert_eq!(map.unmapped_source.len(), 26, "26 cloth bones must be explicitly listed unmapped");
    assert_eq!(map.unmapped_target.len(), 26);
    assert!((map.hip_height_ratio - 0.7).abs() < 1e-4);

    // Verify finger curl transfers when both sides have fingers.
    let session = RetargetSession::new(src, tgt.clone(), &map, 0).unwrap();
    let rest_w = tgt.node_worlds_with_ik(None, 0.0, true, &[]);
    let anim_w = session.node_worlds_at(0.5, false);
    let finger_idx = tgt.nodes.iter().position(|n| n.name == "index_01_L").unwrap();
    let finger_diff = max_bone_diff(&[rest_w[finger_idx]], &[anim_w[finger_idx]]);
    assert!(finger_diff > 0.05, "index_01_L curl should transfer between 78-bone rigs, got {finger_diff}");
}

#[test]
fn legacy_45_bone_source_on_78_bone_target_holds_extra_bones_at_bind() {
    let src = synthetic_45_bone_rig(0.92, false);
    let tgt = synthetic_78_bone_rig(0.92, false);
    assert!(!matches_canonical_contract(&src));
    assert!(matches_canonical_contract(&tgt));

    let map = RetargetMap::build(&src, &tgt, None).unwrap();
    // Target's extra bones (root, clavicles, 30 fingers) must be listed in unmapped_target!
    for extra in ["root", "clavicle_L", "clavicle_R", "thumb_01_L", "pinky_03_R"] {
        assert!(
            map.unmapped_target.iter().any(|b| b == extra),
            "expected extra bone {extra} in unmapped_target: {:?}",
            map.unmapped_target
        );
    }

    let session = RetargetSession::new(src, tgt.clone(), &map, 0).unwrap();
    let bones_t05 = session.bones_at(0.5, false);
    // Target `root` (joint 0) has no animated ancestor, so its skinning matrix MUST stay identity!
    let root_j = tgt.joints.iter().position(|j| j.name == "root").unwrap();
    assert!(
        max_bone_diff(&[bones_t05[root_j]], &[rendom_mesh::IDENTITY_BONE]) < 1e-6,
        "root on 78-bone target must stay held at bind when source is 45-bone"
    );

    // Clavicles and fingers must have ZERO local rotation delta from bind (relative to their parent)!
    let rest_w = tgt.node_worlds_with_ik(None, 0.0, true, &[]);
    let anim_w = session.node_worlds_at(0.5, false);
    for held in ["clavicle_L", "clavicle_R", "thumb_01_L", "index_02_R", "pinky_03_L"] {
        let idx = tgt.nodes.iter().position(|n| n.name == held).unwrap();
        let parent = tgt.nodes[idx].parent.unwrap() as usize;
        let rest_local = rendom_mesh::mul_bone(&invert_rigid(&rest_w[parent]), &rest_w[idx]);
        let anim_local = rendom_mesh::mul_bone(&invert_rigid(&anim_w[parent]), &anim_w[idx]);
        let diff = max_bone_diff(&[rest_local], &[anim_local]);
        assert!(diff < 1e-5, "extra bone {held} drifted from bind local transform by {diff}");
    }
}

#[test]
fn auto_map_45_to_15_and_7_and_mixamo_plus_override() {
    let src45 = synthetic_45_bone_rig(0.92, true); // T-pose source
    let tgt15 = synthetic_15_bone_rig(0.48);       // Straight-down arms, shorter target
    let tgt7 = synthetic_7_bone_rig(0.60);         // Seated bent arms, no legs/hands
    let mixamo = synthetic_mixamo_rig();

    let map15 = RetargetMap::build(&src45, &tgt15, None).unwrap();
    assert!(map15.unmapped_target.is_empty(), "all 15 target bones must map: {:?}", map15.unmapped_target);
    assert_eq!(map15.unmapped_source.len(), 28, "26 cloth + 2 toe bones unmapped on 15-bone target");
    // T-pose source vs straight-down target arm must report ~90 deg rest offset on uarm_R!
    let arm_r = map15.chains.iter().find(|c| c.name == "arm_R").unwrap();
    assert!(
        (arm_r.rest_offsets[0].angle_deg - 90.0).abs() < 2.0,
        "expected ~90 deg T-pose->straight rest offset, got {:?}",
        arm_r.rest_offsets[0]
    );

    // At t=0.5 source drops right arm from T-pose straight down (-Z): aligned target arm MUST also point down (-Z),
    // NOT clip 90 deg inward into the ribs!
    let sess15 = RetargetSession::new(src45.clone(), tgt15.clone(), &map15, 0).unwrap();
    let w15 = sess15.node_worlds_at(0.5, false);
    let shoulder = pos(&w15[6]);
    let elbow = pos(&w15[7]);
    let dir_z = (elbow[2] - shoulder[2]) / dist(shoulder, elbow);
    assert!(
        dir_z < -0.95,
        "T-pose->straight aligned arm should point straight down (-Z), got dir_z={dir_z}"
    );

    // 45 -> 7-bone seated target: all 7 bones map, no crash without legs or hands, bent forearm aligned!
    let map7 = RetargetMap::build(&src45, &tgt7, None).unwrap();
    assert!(map7.unmapped_target.is_empty(), "all 7 target bones must map: {:?}", map7.unmapped_target);
    let sess7 = RetargetSession::new(src45.clone(), tgt7.clone(), &map7, 0).unwrap();
    let bones7 = sess7.bones_at(0.5, false);
    assert!(bones7.iter().all(|b| b.iter().flatten().all(|x| x.is_finite())));

    // Mixamo -> 15-bone auto-map.
    let map_mix = RetargetMap::build(&mixamo, &tgt15, None).unwrap();
    assert!(map_mix.unmapped_target.is_empty(), "Mixamo->15 unmapped: {:?}", map_mix.unmapped_target);

    // JSON override: rename spine -> core_spine and force custom chain.
    let ov_json = r#"{
        "rename_chains": {"spine": "core_spine"},
        "ik": {"feet": true, "plant_speed": 0.2, "plant_height": 0.05, "hands": {"left": "none", "right": "source_scaled", "solver": "two_bone"}}
    }"#;
    let ov = RetargetMap::parse_override(ov_json).unwrap();
    let map_ov = RetargetMap::build(&src45, &tgt15, Some(&ov)).unwrap();
    assert!(map_ov.chains.iter().any(|c| c.name == "core_spine"));
    assert_eq!(map_ov.ik.hands.right, HandIkMode::SourceScaled);
}

#[test]
fn straight_legs_keep_their_knees_when_the_recording_slides() {
    let mut source = synthetic_15_bone_rig(0.85);
    let z = source.nodes[0].translation[2];
    source.clips.push(Clip {
        name: "slide".into(),
        duration: 1.5,
        channels: vec![Channel {
            node: 0,
            times: vec![0.0, 1.0, 1.05, 1.5],
            values: Track::Translation(vec![
                [0.0, 0.0, z],
                [0.0, 0.04, z],
                [0.0, 0.04, z],
                [0.0, 0.3, z],
            ]),
            interpolation: Interpolation::Linear,
        }],
    });
    let mut target = synthetic_15_bone_rig(0.70);
    for (shin, foot) in [(10, 11), (13, 14)] {
        target.nodes[shin].translation[2] -= 0.08;
        target.nodes[foot].translation[2] += 0.08;
    }
    let target = build_skeleton_from_nodes(target.nodes, Vec::new());
    let mut map = RetargetMap::build(&source, &target, None).unwrap();
    let mut old_map = serde_json::to_value(&map).unwrap();
    old_map["ik"].as_object_mut().unwrap().remove("leg_reach");
    old_map["ik"]
        .as_object_mut()
        .unwrap()
        .remove("foot_pitch_degrees");
    assert_eq!(RetargetMap::from_json(&old_map.to_string()).unwrap(), map);

    let session = RetargetSession::new(source.clone(), target.clone(), &map, 0).unwrap();
    let metrics = session.measure(&map, 24.0);
    map.ik.feet = false;
    let fk = RetargetSession::new(source.clone(), target.clone(), &map, 0).unwrap();
    assert!(metrics.pelvis_height_max_mm < 0.001, "{metrics:?}");
    assert!(metrics.pelvis_horizontal_max_mm > 20.0, "{metrics:?}");
    for leg in [metrics.left_leg.unwrap(), metrics.right_leg.unwrap()] {
        let [[start, end]] = leg.plants_seconds.as_slice() else {
            panic!("{leg:?}")
        };
        assert_eq!(*start, 0.0);
        assert!((1.0..1.07).contains(end));
        assert!(leg.ankle_drift_max_mm < 5.0, "{leg:?}");
        assert!(
            leg.stance_knee_error_deg.as_ref().unwrap().max < 1.0,
            "{leg:?}"
        );
        assert!(
            leg.target_knee_step_max_deg <= leg.source_knee_step_max_deg + 0.5,
            "{leg:?}"
        );
    }
    assert!(
        dist(
            pos(&fk.node_worlds_at(0.0, false)[11]),
            pos(&fk.node_worlds_at(1.0, false)[11])
        ) > 0.030
    );
    let pelvis_offset = |t| {
        sub(
            pos(&session.node_worlds_at(t, false)[0]),
            pos(&fk.node_worlds_at(t, false)[0]),
        )
    };
    let released = pelvis_offset(1.5);
    assert!(
        dist(released, [0.0; 3]) > 0.020,
        "release returned the correction: {released:?}"
    );
    for i in 26..36 {
        let step = dist(
            pelvis_offset(i as f32 / 24.0),
            pelvis_offset((i + 1) as f32 / 24.0),
        );
        assert!(
            step < 0.002,
            "release drove pelvis {step} metres in one frame"
        );
    }
    let copy_speed = metrics.pelvis_speed_change_copy.as_ref().unwrap();
    let locked_speed = metrics.pelvis_speed_change_target.as_ref().unwrap();
    assert!(locked_speed.max_mm_per_frame <= copy_speed.max_mm_per_frame * 1.10);
    let row: Vec<_> = (0..=36)
        .map(|i| session.bones_at(i as f32 / 24.0, false))
        .collect();
    map.ik.feet = true;
    let isolated = RetargetSession::new(source, target, &map, 0).unwrap();
    for i in [36, 24, 8, 0, 13] {
        assert_eq!(isolated.bones_at(i as f32 / 24.0, false), row[i]);
    }
}

#[test]
fn boot_pitch_calibrates_from_stance_and_does_not_snap_in_swing() {
    let make_rig = |slope: f32| {
        let mut nodes = synthetic_15_bone_rig(0.85).nodes;
        for (name, ankle) in [("toe_L", 11), ("toe_R", 14)] {
            nodes.push(node(
                name,
                Some(ankle),
                [0.0, 0.12, 0.12 * slope.tan()],
                UPRIGHT,
            ));
        }
        let mut rig = build_skeleton_from_nodes(nodes, Vec::new());
        for ankle in [11, 14] {
            let at = pos(&rig.node_worlds_with_ik(None, 0.0, false, &[])[ankle]);
            for y in [-0.06, 0.14] {
                rig.rest_places.push([at[0], y, 0.0]);
                rig.rest_normals.push([0.0, 0.0, -1.0]);
                rig.weights.push(rendom_mesh::SkinWeight {
                    joints: [ankle as u16, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
        rig
    };
    let mut source = make_rig(0.0);
    let target = make_rig(-38.0_f32.to_radians());
    let height = source.nodes[0].translation[2];
    source.clips.push(Clip {
        name: "roll".into(),
        duration: 1.5,
        channels: vec![
            Channel {
                node: 0,
                times: vec![0.0, 0.5, 0.75, 1.25, 1.5],
                values: Track::Translation(vec![
                    [0.0, 0.0, height],
                    [0.0, 0.0, height],
                    [0.0, 0.0, height + 0.07],
                    [0.0, 0.0, height + 0.07],
                    [0.0, 0.0, height],
                ]),
                interpolation: Interpolation::Linear,
            },
            Channel {
                node: 11,
                times: vec![0.0, 0.5, 0.85, 1.15, 1.5],
                values: Track::Rotation(
                    [0.0_f32, 0.0, 25.0, -25.0, 0.0]
                        .map(|deg| turn_around([1.0, 0.0, 0.0], deg.to_radians()))
                        .to_vec(),
                ),
                interpolation: Interpolation::Linear,
            },
        ],
    });
    let mut map = RetargetMap::build(&source, &target, None).unwrap();
    let session = RetargetSession::new(source.clone(), target.clone(), &map, 0).unwrap();
    let auto = session.measure(&map, 24.0).left_leg.unwrap();
    assert!((auto.foot_pitch_degrees + 38.0).abs() < 1.0, "{auto:?}");
    assert!(auto.swing_knee_error_deg.is_some());
    assert!(
        auto.target_boot_turn_max_deg.unwrap() <= auto.source_boot_turn_max_deg.unwrap() + 3.0,
        "{auto:?}"
    );
    assert!(auto.toe_drift_max_mm.unwrap() < 5.0, "{auto:?}");

    map.ik.foot_pitch_degrees = [Some(0.0), None];
    let manual = RetargetSession::new(source, target, &map, 0).unwrap();
    let manual = manual.measure(&map, 24.0);
    assert_eq!(manual.left_leg.unwrap().foot_pitch_degrees, 0.0);
    assert!((manual.right_leg.unwrap().foot_pitch_degrees + 38.0).abs() < 1.0);
}

#[test]
fn rigid_toe_keeps_two_skinned_sole_pads_aligned_with_feet_on_or_off() {
    let make_rig = |rest_bend| {
        let mut nodes = synthetic_15_bone_rig(0.85).nodes;
        for (name, ankle) in [("toe_L", 11), ("toe_R", 14)] {
            nodes.push(node(
                name,
                Some(ankle),
                [0.0, 0.09, -0.035],
                turn_around([1.0, 0.0, 0.0], rest_bend),
            ));
        }
        let mut rig = build_skeleton_from_nodes(nodes, Vec::new());
        let worlds = rig.node_worlds_with_ik(None, 0.0, false, &[]);
        for (heel, toe) in [(11, 15), (14, 16)] {
            let at = pos(&worlds[heel]);
            for (bone, start, end) in [(heel, -0.08, 0.075), (toe, 0.09, 0.17)] {
                for x in [-0.045, 0.045] {
                    for y in [start, end] {
                        rig.rest_places.push([at[0] + x, y, 0.0]);
                        rig.rest_normals.push([0.0, 0.0, -1.0]);
                        rig.weights.push(rendom_mesh::SkinWeight {
                            joints: [bone as u16, 0, 0, 0],
                            weights: [1.0, 0.0, 0.0, 0.0],
                        });
                    }
                }
            }
        }
        rig
    };
    let mut source = make_rig(0.0);
    let target = make_rig(-0.2);
    let height = source.nodes[0].translation[2];
    let times = vec![0.0, 0.45, 0.75, 1.0, 1.3, 1.6];
    source.clips.push(Clip {
        name: "toe roll".into(),
        duration: 1.6,
        channels: vec![
            Channel {
                node: 0,
                times: times.clone(),
                values: Track::Translation(
                    [0.0, 0.0, 0.10, 0.12, 0.09, 0.0]
                        .map(|raise| [0.0, 0.0, height + raise])
                        .to_vec(),
                ),
                interpolation: Interpolation::Linear,
            },
            Channel {
                node: 15,
                times,
                values: Track::Rotation(
                    [20.0_f32, 20.0, 75.0, 75.0, -20.0, 20.0]
                        .map(|degrees| turn_around([1.0, 0.0, 0.0], degrees.to_radians()))
                        .to_vec(),
                ),
                interpolation: Interpolation::Linear,
            },
        ],
    });
    let mut map = RetargetMap::build(&source, &target, None).unwrap();
    let mut old = serde_json::to_value(&map).unwrap();
    old["ik"]
        .as_object_mut()
        .unwrap()
        .remove("toe_bend_max_degrees");
    assert_eq!(RetargetMap::from_json(&old.to_string()).unwrap(), map);

    let shoe = RetargetSession::new(source.clone(), target.clone(), &map, 0).unwrap();
    let result = shoe.measure(&map, 24.0).left_leg.unwrap();
    assert!(
        (result.toe_neutral_degrees.unwrap() - 20.0).abs() < 1.0,
        "{result:?}"
    );
    let bend = result.sole_bend_max_degrees.unwrap();
    assert!((25.0..30.01).contains(&bend), "{result:?}");
    assert!(
        result.sole_bend_step_max_degrees.unwrap() < 15.0,
        "{result:?}"
    );

    map.ik.toe_bend_max_degrees = rendom_mesh::ToeBendLimit::Symmetric(0.0);
    for feet in [false, true] {
        map.ik.feet = feet;
        let boot = RetargetSession::new(source.clone(), target.clone(), &map, 0).unwrap();
        let rest = target.node_worlds_with_ik(None, 0.0, false, &[]);
        for i in 0..=96 {
            let frame = boot.node_worlds_at(i as f32 / 60.0, false);
            for (foot, toe) in [(11, 15), (14, 16)] {
                let bind = rendom_mesh::mul_bone(&invert_rigid(&rest[foot]), &rest[toe]);
                let posed = rendom_mesh::mul_bone(&invert_rigid(&frame[foot]), &frame[toe]);
                assert!(max_bone_diff(&[bind], &[posed]) <= 1e-5);
            }
        }
        let metrics = boot.measure(&map, 60.0);
        for leg in [metrics.left_leg.unwrap(), metrics.right_leg.unwrap()] {
            assert!(leg.sole_bend_max_degrees.unwrap() < 0.1, "{leg:?}");
            assert!(leg.sole_bend_step_max_degrees.unwrap() < 0.1, "{leg:?}");
        }
    }
}

#[test]
fn rigid_boot_sole_stays_on_the_floor_through_both_rolls() {
    // One foot lands on its heel, stands, then rolls onto its toe. Position
    // tracks keep the active edge stationary, with a flat recorded ankle
    // rotation during the rise onto the toe.
    let mut target = synthetic_45_bone_rig(0.85, false);
    target.clips.clear();
    let ankle = 7;
    let rest = target.node_worlds_with_ik(None, 0.0, false, &[]);
    let at = pos(&rest[ankle]);
    for z in [0.0, 0.06] {
        for y in [-0.08, 0.18] {
            for x in [-0.045, 0.045] {
                target.rest_places.push([at[0] + x, y, z]);
                target.rest_normals.push([0.0, 0.0, -1.0]);
                target.weights.push(rendom_mesh::SkinWeight {
                    joints: [ankle as u16, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
    }

    let mut source = target.clone();
    let hip = source.nodes[0].translation[2];
    let times: Vec<_> = (0..=77).map(|key| key as f32 / 48.0).collect();
    let mut positions = Vec::new();
    let mut rotations = Vec::new();
    for &t in &times {
        let heel = (1.0 - t / 0.18).max(0.0);
        let toe = ((t - 0.66) / 0.22).clamp(0.0, 1.0);
        let pitch = 0.30 * heel - 0.46 * toe;
        let edge = if pitch >= 0.0 { -0.08 } else { 0.18 };
        let swing = ((t - 0.88) / 0.54).clamp(0.0, 1.0);
        let progress = swing * swing * (3.0 - 2.0 * swing);
        let side_roll = 0.10
            * ((t - 0.2) / 0.1).clamp(0.0, 1.0)
            * ((0.66 - t) / 0.1).clamp(0.0, 1.0)
            + 0.32 * (std::f32::consts::PI * swing).sin().powi(2);
        positions.push([
            0.0,
            (edge * (1.0 - pitch.cos()) - at[2] * pitch.sin()) * (1.0 - progress)
                + 0.42 * progress,
            hip + (-edge * pitch.sin() - at[2] * (1.0 - pitch.cos())) * (1.0 - progress)
                + 0.10 * (std::f32::consts::PI * swing).sin(),
        ]);
        let captured_pitch = 0.30 * heel - 0.16 * toe - 0.40 * (std::f32::consts::PI * swing).sin();
        rotations.push(rendom_core::math::turn_after(
            turn_around([1.0, 0.0, 0.0], captured_pitch),
            turn_around([0.0, 1.0, 0.0], side_roll),
        ));
    }
    source.clips.push(Clip {
        name: "heel and toe".into(),
        duration: *times.last().unwrap(),
        channels: vec![
            Channel {
                node: 0,
                times: times.clone(),
                values: Track::Translation(positions),
                interpolation: Interpolation::Linear,
            },
            Channel {
                node: ankle as u32,
                times,
                values: Track::Rotation(rotations),
                interpolation: Interpolation::Linear,
            },
        ],
    });
    let mut map = RetargetMap::build(&source, &target, None).unwrap();
    map.ik.toe_bend_max_degrees = rendom_mesh::ToeBendLimit::Symmetric(0.0);
    map.ik.foot_pitch_degrees = [Some(0.0); 2];
    let boot = RetargetSession::new(source, target.clone(), &map, 0).unwrap();
    for key in 3..=38 {
        let time = key as f32 / 48.0;
        let shape = target.skin(&boot.bones_at(time, false));
        let gap = shape.places.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        assert!(gap.abs() <= 0.002, "sole gap at {time:.3}s was {gap:.4} m");
        if key == 4 || key == 38 {
            let heel = shape.places[0][2];
            let toe = shape.places[2][2];
            let lift = if key == 4 { toe - heel } else { heel - toe };
            assert!(lift > 0.012, "boot failed to roll at {time:.3}s");
        }
        if key == 24 {
            assert!((shape.places[0][2] - shape.places[1][2]).abs() <= 0.002);
        }
    }

    let swing: Vec<_> = (38..=77)
        .map(|key| {
            let time = key as f32 / 48.0;
            let skin = target.skin(&boot.bones_at(time, false));
            let gap = skin.places.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
            let aim = boot.node_worlds_at(time, false)[ankle];
            (gap, aim[2][1].asin(), aim[2][0].asin())
        })
        .collect();
    let release = swing.iter().position(|&(gap, _, _)| gap > 0.003).unwrap();
    let landing = (release + 8..swing.len()).find(|&f| swing[f].0 < 0.002).unwrap();
    let mid = release.midpoint(landing);
    for pair in swing[release - 1..=mid].windows(2) {
        assert!(pair[1].1 - pair[0].1 <= 0.002, "toe lifted back toward flat in early swing");
    }
    assert!(swing[release].2.abs() < 0.035, "the side roll snapped on at release");
    assert!(swing[mid].2.abs() > 0.10, "the recorded roll never grew in swing");
    assert!(swing[landing].2.abs() < 0.035, "the roll was still present when the heel landed");
}

fn clearance_fixture(half_width: f32) -> (Skeleton, Skeleton, Vec<[u32; 3]>) {
    let source = synthetic_45_bone_rig(0.85, false);
    let mut target = source.clone();
    target.clips.clear();
    let bind = target.node_worlds_with_ik(None, 0.0, false, &[]);
    let mut triangles = Vec::new();
    for foot in [7, 11] {
        let start = target.rest_places.len() as u32;
        for z in [0.0, 0.12] {
            for y in [-0.08, 0.13] {
                for x in [-half_width, half_width] {
                    target.rest_places.push([bind[foot][0][3] + x, y, z]);
                    target.rest_normals.push([0.0, 0.0, 1.0]);
                    target.weights.push(rendom_mesh::SkinWeight {
                        joints: [foot as u16, 0, 0, 0],
                        weights: [1.0, 0.0, 0.0, 0.0],
                    });
                }
            }
        }
        let faces = [
            [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5],
            [2, 3, 6, 7], [0, 2, 4, 6], [1, 3, 5, 7],
        ];
        for [a, b, c, d] in faces {
            triangles.push([a, b, c].map(|i| start + i));
            triangles.push([b, d, c].map(|i| start + i));
        }
    }
    (source, target, triangles)
}

#[test]
fn narrow_step_clears_the_wide_boot_surfaces() {
    let (source, target, faces) = clearance_fixture(0.08);
    let mut map = RetargetMap::build(&source, &target, None).unwrap();
    map.ik.leg_gap_mm = 5.0;
    let cleared =
        RetargetSession::with_target_triangles(source, target.clone(), &map, 0, &faces).unwrap();
    for key in 0..=48 {
        let shape = target.skin(&cleared.bones_at(key as f32 / 48.0, false));
        let left = shape.places[..8].iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let right = shape.places[8..].iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        assert!(right - left >= 0.005, "key {key} has {:.2} mm across", (right - left) * 1000.0);
    }
}

#[test]
fn clear_step_bakes_identical_bytes_with_clearance_enabled() {
    let (source, target, faces) = clearance_fixture(0.023);
    let mut map = RetargetMap::build(&source, &target, None).unwrap();
    let bake = |map: &RetargetMap| {
        let session = RetargetSession::with_target_triangles(source.clone(), target.clone(), map, 0, &faces).unwrap();
        bake_clip_to_glb(&session, &encode_skeleton_glb(&target, None), 48.0, None).unwrap()
    };
    let original = bake(&map);
    map.ik.leg_gap_mm = 5.0;
    assert_eq!(bake(&map), original);
}

#[test]
fn rigid_boots_leave_the_floor_during_a_recorded_jump() {
    let mut target = synthetic_45_bone_rig(0.85, false);
    target.clips.clear();
    let rest = target.node_worlds_with_ik(None, 0.0, false, &[]);
    for ankle in [7, 11] {
        let centre = pos(&rest[ankle]);
        for x in [-0.045, 0.045] {
            for y in [-0.08, 0.17] {
                target.rest_places.push([centre[0] + x, y, 0.0]);
                target.rest_normals.push([0.0, 0.0, -1.0]);
                target.weights.push(rendom_mesh::SkinWeight {
                    joints: [ankle as u16, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
    }
    let mut source = target.clone();
    let keys: Vec<_> = (0..=48).map(|key| key as f32 / 48.0).collect();
    let hip = source.nodes[0].translation[2];
    let trajectory = keys
        .iter()
        .map(|&time| {
            let flight = (time - 0.25).clamp(0.0, 0.42);
            [0.0, 0.0, hip + 4.9 * flight * (0.42 - flight)]
        })
        .collect();
    source.clips.push(Clip {
        name: "jump".into(),
        duration: 1.0,
        channels: vec![Channel {
            node: 0,
            times: keys,
            values: Track::Translation(trajectory),
            interpolation: Interpolation::Linear,
        }],
    });
    let mut map = RetargetMap::build(&source, &target, None).unwrap();
    map.ik.toe_bend_max_degrees = rendom_mesh::ToeBendLimit::Symmetric(0.0);
    let boot = RetargetSession::new(source, target.clone(), &map, 0).unwrap();
    let gap = |time| target.skin(&boot.bones_at(time, false)).places.iter()
        .map(|p| p[2]).fold(f32::INFINITY, f32::min);
    assert!(gap(0.46) > 0.12, "the jump lost both airborne soles");
    assert!(gap(0.0).abs() <= 0.002 && gap(0.95).abs() <= 0.002);
}

#[test]
fn pelvis_height_fits_longer_thighs_and_thicker_soles_to_contact() {
    let with_soles = |height, extra_thigh, sole_depth| {
        let mut nodes = synthetic_15_bone_rig(0.85).nodes;
        nodes[0].translation[2] = height;
        for shin in [10, 13] {
            nodes[shin].translation[2] -= extra_thigh;
        }
        let mut rig = build_skeleton_from_nodes(nodes, Vec::new());
        let worlds = rig.node_worlds_with_ik(None, 0.0, false, &[]);
        // A weighted reference corner establishes the floor independently of
        // the raised shoes in this fixture.
        rig.rest_places.push([0.0; 3]);
        rig.rest_normals.push([0.0, 0.0, 1.0]);
        rig.weights.push(rendom_mesh::SkinWeight::default());
        for ankle in [11, 14] {
            let at = pos(&worlds[ankle]);
            for x in [-0.04, 0.04] {
                for y in [-0.05, 0.10] {
                    rig.rest_places.push([at[0] + x, y, at[2] - sole_depth]);
                    rig.rest_normals.push([0.0, 0.0, -1.0]);
                    rig.weights.push(rendom_mesh::SkinWeight {
                        joints: [ankle as u16, 0, 0, 0],
                        weights: [1.0, 0.0, 0.0, 0.0],
                    });
                }
            }
        }
        rig
    };
    let mut source = with_soles(0.85, 0.0, 0.08);
    let target = with_soles(1.05, 0.09, 0.12);
    source.clips.push(Clip {
        name: "stand".into(),
        duration: 1.0,
        channels: Vec::new(),
    });
    let mut map = RetargetMap::build(&source, &target, None).unwrap();
    let live = RetargetSession::new(source.clone(), target.clone(), &map, 0).unwrap();
    let fit = live.measure(&map, 24.0);
    map.ik.feet = false;
    let copy = RetargetSession::new(source, target, &map, 0)
        .unwrap()
        .measure(&map, 24.0);
    assert!(copy.left_leg.unwrap().planted_sole_gap.unwrap().min_mm > 50.0);
    let height = fit.pelvis_height_fit.unwrap();
    assert!(height.constant_mm < -50.0);
    assert!(height.max_offset_step_mm < 0.001);
    for leg in [fit.left_leg.unwrap(), fit.right_leg.unwrap()] {
        let gap = leg.planted_sole_gap.unwrap();
        assert!(gap.max_mm < 0.1 && gap.min_mm > -0.1, "{gap:?}");
        assert!(leg.stance_knee_error_deg.unwrap().max < 0.1);
    }
}

#[test]
fn touchdown_does_not_reverse_the_step_and_swing_clears_the_floor() {
    let with_soles = |toe_y| {
        let mut rig = synthetic_15_bone_rig(0.85);
        let worlds = rig.node_worlds_with_ik(None, 0.0, false, &[]);
        for ankle in [11, 14] {
            let at = pos(&worlds[ankle]);
            for x in [-0.04, 0.04] {
                for y in [-0.04, toe_y] {
                    rig.rest_places.push([at[0] + x, y, 0.0]);
                    rig.rest_normals.push([0.0, 0.0, -1.0]);
                    rig.weights.push(rendom_mesh::SkinWeight {
                        joints: [ankle as u16, 0, 0, 0],
                        weights: [1.0, 0.0, 0.0, 0.0],
                    });
                }
            }
        }
        rig
    };
    let mut source = with_soles(0.06);
    let target = with_soles(0.25);
    let height = source.nodes[0].translation[2];
    let times = vec![0.0, 0.20, 0.40, 0.60, 0.80, 1.0, 1.25];
    let travel = [(0.0, 0.0), (0.0, 0.0), (0.06, 0.06), (0.17, 0.06), (0.25, 0.03), (0.29, 0.0), (0.29, 0.0)];
    let mut channels = vec![Channel {
        node: 0,
        times: times.clone(),
        values: Track::Translation(travel.map(|(y, z)| [0.0, y, height + z]).to_vec()),
        interpolation: Interpolation::Linear,
    }];
    for ankle in [11, 14] {
        channels.push(Channel {
            node: ankle,
            times: times.clone(),
            values: Track::Rotation(
                [0.0, 0.0, -0.5, -0.5, -0.40, -0.30, -0.30]
                    .map(|pitch| turn_around([1.0, 0.0, 0.0], pitch))
                    .to_vec(),
            ),
            interpolation: Interpolation::Linear,
        });
    }
    source.clips.push(Clip { name: "step".into(), duration: 1.25, channels });
    let mut map = RetargetMap::build(&source, &target, None).unwrap();
    map.ik.foot_pitch_degrees = [Some(0.0); 2];
    let lock = RetargetSession::new(source.clone(), target.clone(), &map, 0).unwrap();
    map.ik.feet = false;
    let free = RetargetSession::new(source, target.clone(), &map, 0).unwrap();
    let hip_height = |session: &RetargetSession, frame| {
        let worlds = session.node_worlds_at(frame as f32 / 24.0, false);
        (pos(&worlds[9])[2] + pos(&worlds[12])[2]) * 0.5
    };
    let mut previous = [0.0; 2];
    let mut added_acceleration = 0.0_f32;
    for frame in 0..=30 {
        let correction = hip_height(&lock, frame) - hip_height(&free, frame);
        if frame >= 2 {
            let acceleration = correction - 2.0 * previous[1] + previous[0];
            added_acceleration = added_acceleration.max(acceleration.abs());
        }
        previous = [previous[1], correction];
    }
    assert!(
        added_acceleration <= 0.003,
        "foot lock added {added_acceleration} m/frame² to hip acceleration"
    );
    let mut last = pos(&lock.node_worlds_at(0.79, false)[11])[1];
    let mut largest_reverse = 0.0_f32;
    for frame in 80..=112 {
        let y = pos(&lock.node_worlds_at(frame as f32 / 100.0, false)[11])[1];
        largest_reverse = largest_reverse.max(last - y);
        last = y;
    }
    let skin = target.skin(&lock.bones_at(0.50, false));
    let swing_gap = skin.places[..4].iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
    assert!(
        largest_reverse <= 0.005 && swing_gap >= 0.010,
        "touchdown reversed {largest_reverse} m and swing cleared {swing_gap} m",
    );
}

#[test]
fn foot_plant_skate_under_2mm_hand_ik_under_5mm_and_bake_matches_live() {
    let mut src45 = synthetic_45_bone_rig(0.92, false);
    src45.clips[0].duration = 1.35;
    let tgt15 = synthetic_15_bone_rig(0.50);

    // 1. Foot skate test + reachable hand contact target (World point within target arm's reach).
    let mut map = RetargetMap::build(&src45, &tgt15, None).unwrap();
    // Right shoulder on tgt15 is at [0.175, 0.0, 0.50 + 0.06 + 0.275 = 0.835], arm len = 0.39 m.
    // Pick a reachable target at [0.22, 0.15, 0.58] (~0.30 m from shoulder).
    map.ik = RetargetIkConfig {
        feet: true,
        plant_speed: 0.15,
        plant_height: 0.04,
        hands: HandIkConfig {
            left: HandIkMode::World([-0.20, 1.50, 0.90]), // intentionally unreachable (> 1.5 m away!)
            right: HandIkMode::World([0.22, 0.15, 0.58]), // reachable contact target
            solver: HandSolver::TwoBone,
        },
        ..RetargetIkConfig::default()
    };
    let session = RetargetSession::new(src45.clone(), tgt15.clone(), &map, 0).unwrap();
    let metrics = session.measure(&map, 24.0);
    assert!(metrics.planted_frames_r > 10, "expected planted right foot frames");
    assert!(
        metrics.foot_skate_l_max_mm <= 2.0 && metrics.foot_skate_r_max_mm <= 2.0,
        "foot skate exceeded 2 mm: L={} mm, R={} mm",
        metrics.foot_skate_l_max_mm,
        metrics.foot_skate_r_max_mm
    );
    let right_err = metrics.hand_error_r_max_mm.expect("right hand error reported");
    assert!(right_err <= 5.0, "reachable right hand error {right_err} mm exceeded 5 mm");
    assert_eq!(metrics.hand_r_unreachable_frames, 0);
    assert_eq!(
        metrics.hand_l_unreachable_frames, metrics.frames,
        "too-short left arm must report unreachable frames"
    );
    assert!(metrics.hand_error_l_max_mm.unwrap() > 500.0);

    // 2. Bake to GLB: verify existing clip + mesh preserved bit-identically and bake vs live <= 1e-5!
    let tgt_glb = encode_skeleton_glb(&tgt15, Some("existing_idle"));
    let baked_glb = bake_clip_to_glb(&session, &tgt_glb, 24.0, None).unwrap();
    let orig_mesh = Mesh::of(&rendom_mesh::Bytes {
        name: "tgt.glb".into(),
        file: tgt_glb.clone(),
        beside: BTreeMap::new(),
    })
    .unwrap();
    let baked_mesh = Mesh::of(&rendom_mesh::Bytes {
        name: "baked.glb".into(),
        file: baked_glb.clone(),
        beside: BTreeMap::new(),
    })
    .unwrap();
    assert_eq!(orig_mesh.corners, baked_mesh.corners, "mesh corners must stay bit-identical");
    assert_eq!(orig_mesh.triangles, baked_mesh.triangles, "mesh triangles must stay bit-identical");

    let baked_skel = baked_mesh.skeleton.as_ref().unwrap();
    assert!(baked_skel.clip_index("existing_idle").is_some(), "other clips must be kept");
    let baked_idx = baked_skel.clip_index("step_raise").expect("baked clip present");
    let times = &baked_skel.clips[baked_idx].channels[0].times;
    assert_eq!(&times[times.len() - 2..], &[32.0 / 24.0, 1.35]);
    let mut max_diff = 0.0_f32;
    for &t in times {
        let live_b = session.bones_at(t, false);
        let baked_b = baked_skel.bones_at(baked_idx, t, false);
        max_diff = max_diff.max(max_bone_diff(&live_b, &baked_b));
    }
    assert!(
        max_diff <= 1e-5,
        "bake vs live bone matrix diff {max_diff} exceeded 1e-5"
    );
}

#[derive(Deserialize)]
struct ProofCase {
    source: String,
    clip: String,
    #[serde(default)]
    source_velocity: [f32; 2],
    right_contact_seconds: Option<f32>,
}

#[derive(Deserialize)]
struct ProofManifest {
    targets: Vec<String>,
    cases: Vec<ProofCase>,
    mismatch_source: String,
    mismatch: Vec<String>,
}

fn read_rig(dir: &Path, file: &str) -> Skeleton {
    Mesh::read(&dir.join(file)).unwrap().skeleton.unwrap()
}

fn node_index(skel: &Skeleton, bone: &str) -> usize {
    skel.nodes.iter().position(|node| node.name == bone).unwrap()
}

fn target_contact(
    source: &Skeleton,
    target: &Skeleton,
    map: &RetargetMap,
    clip: usize,
    time: f32,
) -> (Vec3, f32) {
    let arm = map.chains.iter().find(|chain| chain.name == "arm_R").unwrap();
    let points = |rig: &Skeleton, names: &[String], worlds: &[BoneMatrix]| {
        let n = names.len();
        [n - 3, n - 2, n - 1].map(|i| pos(&worlds[node_index(rig, &names[i])]))
    };
    let src_rest = source.node_worlds_with_ik(None, 0.0, false, &[]);
    let tgt_rest = target.node_worlds_with_ik(None, 0.0, false, &[]);
    let src_pos = source.node_worlds_with_ik(Some(clip), time, false, &[]);
    let preliminary = RetargetSession::new(source.clone(), target.clone(), map, clip).unwrap();
    let tgt_pos = preliminary.node_worlds_at(time, false);
    let [a, b, c] = points(source, &arm.source, &src_rest);
    let [x, y, z] = points(target, &arm.target, &tgt_rest);
    let [shoulder, _, palm] = points(source, &arm.source, &src_pos);
    let [tgt_shoulder, _, _] = points(target, &arm.target, &tgt_pos);
    let ratio = (dist(x, y) + dist(y, z)) / (dist(a, b) + dist(b, c));
    (std::array::from_fn(|i| tgt_shoulder[i] + (palm[i] - shoulder[i]) * ratio), ratio)
}

fn foot_corners(rig: &Skeleton, chain: &[String]) -> Vec<usize> {
    let joints: Vec<_> = rig.joints.iter().enumerate()
        .filter_map(|(i, joint)| chain[2..].contains(&joint.name).then_some(i as u16))
        .collect();
    rig.weights.iter().enumerate().filter_map(|(i, skin)| {
        let weight = skin.joints.iter().zip(skin.weights)
            .filter(|(joint, _)| joints.contains(joint))
            .map(|(_, weight)| weight)
            .sum::<f32>();
        (weight >= 0.5).then_some(i)
    }).collect()
}

fn timing(dur: f32, mut run: impl FnMut(f32)) -> [f64; 2] {
    run(0.0);
    let mut samples: Vec<_> = (0..100).map(|i| {
        let start = Instant::now();
        run(i as f32 * dur / 100.0);
        start.elapsed().as_secs_f64() * 1000.0
    }).collect();
    samples.sort_by(f64::total_cmp);
    [samples[50], samples[94]]
}

#[test]
fn real_rigs_retarget_bench_when_env_set() {
    let Ok(dir_str) = std::env::var("RENDOM_BENCH_RETARGET_DIR") else {
        return;
    };
    let dir = Path::new(&dir_str);
    let manifest: ProofManifest = serde_json::from_slice(
        &std::fs::read(dir.join("proof.json")).unwrap()
    ).unwrap();
    let mut failures = Vec::new();
    for case in &manifest.cases {
        let src = read_rig(dir, &case.source);
        let clip = src.clip_index(&case.clip).unwrap();
        for file in &manifest.targets {
            let tgt = read_rig(dir, file);
            assert!(matches_canonical_contract(&tgt));
            let original = std::fs::read(dir.join(file)).unwrap();
            let mut map = RetargetMap::build(&src, &tgt, None).unwrap();
            if matches_canonical_contract(&src) {
                assert_eq!(map.chains.len(), CANONICAL_CHAINS.len());
            }
            map.ik.source_velocity = case.source_velocity;
            let label = format!("{}/{}", case.clip, file);
            eprintln!("{label}: {} -> {} bones, {} chains, unmapped {}/{}",
                src.joints.len(), tgt.joints.len(), map.chains.len(),
                map.unmapped_source.len(), map.unmapped_target.len());

            let contact = case.right_contact_seconds.map(|time| {
                let (goal, ratio) = target_contact(&src, &tgt, &map, clip, time);
                eprintln!("  fixed right palm IK goal at source {time:.3}s, ratio={ratio:.6}, xyz={goal:?}");
                map.ik.hands.right = HandIkMode::World(goal);
                map.ik.hands.solver = HandSolver::TwoBone;
                goal
            });
            let live = RetargetSession::new(src.clone(), tgt.clone(), &map, clip).unwrap();
            let locked = live.measure(&map, 24.0);
            let baking = Instant::now();
            let baked_name = format!("retargeted_{}", case.clip);
            let baked_bytes = bake_clip_to_glb(&live, &original, 24.0, Some(&baked_name)).unwrap();
            let bake_ms = baking.elapsed().as_secs_f64() * 1000.0;
            let baked = Mesh::of(&rendom_mesh::Bytes {
                name: "baked.glb".into(),
                file: baked_bytes,
                beside: BTreeMap::new(),
            }).unwrap().skeleton.unwrap();
            let baked_id = baked.clip_index(&baked_name).unwrap();
            assert_eq!(baked.clips[..tgt.clips.len()], tgt.clips, "{label}: existing clips changed");
            let dur = live.duration();
            let perf = timing(dur, |t| { std::hint::black_box(live.bones_at(t, false)); });
            let times: Vec<_> = (0..=(dur * 24.0).ceil() as usize)
                .map(|n| (n as f32 / 24.0).min(dur)).collect();
            let max_diff = times.iter().map(|&t| {
                max_bone_diff(&live.bones_at(t, false), &baked.bones_at(baked_id, t, false))
            }).fold(0.0_f32, f32::max);
            assert!(max_diff <= 1e-5, "{label}: bake/live differs by {max_diff}");
            eprintln!("  bake={bake_ms:.2}ms, live median/p95={:.4}/{:.4}ms, bake/live={max_diff:.2e}", perf[0], perf[1]);

            let walking = case.source_velocity != [0.0; 2];
            if walking {
                let mut unlocked = map.clone();
                unlocked.ik.plant_lock = false;
                let without = RetargetSession::new(src.clone(), tgt.clone(), &unlocked, clip)
                    .unwrap().measure(&unlocked, 24.0);
                assert_eq!([locked.planted_frames_l, locked.planted_frames_r],
                           [without.planted_frames_l, without.planted_frames_r]);
                eprintln!("  left  plant={} on={:.3}/{:.3}mm off={:.3}/{:.3}mm release={:?}mm/frame",
                    locked.planted_frames_l, locked.foot_skate_l_max_mm, locked.foot_skate_l_mean_mm,
                    without.foot_skate_l_max_mm, without.foot_skate_l_mean_mm, locked.foot_release_l_max_mm);
                eprintln!("  right plant={} on={:.3}/{:.3}mm off={:.3}/{:.3}mm release={:?}mm/frame",
                    locked.planted_frames_r, locked.foot_skate_r_max_mm, locked.foot_skate_r_mean_mm,
                    without.foot_skate_r_max_mm, without.foot_skate_r_mean_mm, locked.foot_release_r_max_mm);
                if locked.planted_frames_l < 2 || locked.planted_frames_r < 2
                    || locked.foot_skate_l_max_mm > 2.0 || locked.foot_skate_r_max_mm > 2.0
                    || locked.foot_release_l_max_mm.is_none() || locked.foot_release_r_max_mm.is_none()
                {
                    failures.push(format!("{label}: real stance gate failed"));
                }
            }

            let sole = ["leg_L", "leg_R"].map(|leg| {
                let chain = map.chains.iter().find(|c| c.name == leg).unwrap();
                let corners = foot_corners(&tgt, &chain.target);
                assert!(!corners.is_empty(), "{file}: foot corners unavailable");
                corners
            });
            let rest_skin = tgt.skin(&tgt.rest_bones());
            let floor = rest_skin.places.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
            let mut lowest = [f32::INFINITY; 2];
            let mut below = [0; 2];
            let mut reachable_errors = Vec::new();
            let mut unreachable = 0;
            let mut max_unreachable_error = 0.0_f32;
            for &t in &times {
                let skinned = tgt.skin(&live.bones_at(t, false));
                for (i, foot) in sole.iter().enumerate() {
                    let z = foot.iter().map(|&j| skinned.places[j][2] - floor)
                        .fold(f32::INFINITY, f32::min);
                    lowest[i] = lowest[i].min(z);
                    below[i] += usize::from(z < -0.00001);
                }
                if let Some(goal) = contact {
                    let wp = live.node_worlds_at(t, false);
                    let chain = &map.chains.iter().find(|c| c.name == "arm_R").unwrap().target;
                    let n = chain.len();
                    let [a, b, c] = [n-3,n-2,n-1].map(|i| pos(&wp[node_index(&tgt, &chain[i])]));
                    let d = dist(a, goal);
                    let l1 = dist(a, b);
                    let l2 = dist(b, c);
                    let error = dist(c, goal) * 1000.0;
                    if d >= (l1 - l2).abs() && d <= l1 + l2 {
                        reachable_errors.push(error);
                    } else {
                        unreachable += 1;
                        max_unreachable_error = max_unreachable_error.max(error);
                    }
                }
            }
            eprintln!("  skinned sole minimum above bind floor L/R={:.3}/{:.3}mm; below (>0.01mm) L/R={}/{} of {}",
                lowest[0]*1000.0, lowest[1]*1000.0, below[0], below[1], times.len());
            if walking && below != [0; 2] {
                failures.push(format!("{label}: feet below floor"));
            }
            if contact.is_some() {
                let error = reachable_errors.iter().copied().reduce(f32::max);
                let mean = reachable_errors.iter().sum::<f32>() / reachable_errors.len() as f32;
                eprintln!("  reachable palm error max={error:?}, mean={mean:.3}mm on {} frames, unreachable={unreachable}, max shortfall={max_unreachable_error:.3}mm", reachable_errors.len());
                if !error.is_some_and(|e| e <= 5.0) {
                    failures.push(format!("{label}: reachable hand gate failed"));
                }
            }
        }
    }

    let legacy = read_rig(dir, &manifest.mismatch_source);
    for file in &manifest.mismatch {
        let target = read_rig(dir, file);
        let map = RetargetMap::build(&legacy, &target, None).unwrap();
        eprintln!("Mismatch {file} ({} bones): chains={:?}; unmapped source={:?}; unmapped target={:?}",
            target.joints.len(), map.chains.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            map.unmapped_source, map.unmapped_target);
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn opposite_facing_and_centered_origin_target_retargets_and_verdict_refuses_bad_clips() {
    use rendom_mesh::audit_clip_motion;

    // Build a simple canonical source biped facing -Y (left = +X, right = -X) with feet at Z = 0.
    let make_biped = |facing_plus_y: bool, z_offset: f32, with_root: bool| -> Skeleton {
        let sx = if facing_plus_y { -1.0_f32 } else { 1.0_f32 };
        let sy = if facing_plus_y { 1.0_f32 } else { -1.0_f32 };
        let mut nodes = Vec::new();
        let pelvis_parent = if with_root {
            nodes.push(node("root", None, [0.0, 0.0, z_offset], UPRIGHT));
            Some(0u32)
        } else {
            None
        };
        let p_idx = nodes.len() as u32;
        let pelvis_t = if with_root {
            [0.0, 0.0, 0.90]
        } else {
            [0.0, 0.0, 0.90 + z_offset]
        };
        nodes.push(node("pelvis", pelvis_parent, pelvis_t, UPRIGHT));
        let sp = nodes.len() as u32;
        nodes.push(node("spine_mid", Some(p_idx), [0.0, 0.0, 0.22], UPRIGHT));
        let ch = nodes.len() as u32;
        nodes.push(node("chest", Some(sp), [0.0, 0.0, 0.22], UPRIGHT));
        nodes.push(node("neck", Some(ch), [0.0, 0.0, 0.14], UPRIGHT));
        let nk = nodes.len() as u32 - 1;
        nodes.push(node("head", Some(nk), [0.0, 0.0, 0.10], UPRIGHT));

        let mut foot_joints = Vec::new();
        for (side, sign) in [("L", 1.0_f32), ("R", -1.0_f32)] {
            let th = nodes.len() as u32;
            nodes.push(node(&format!("thigh_{side}"), Some(p_idx), [sx * sign * 0.10, 0.0, -0.04], UPRIGHT));
            let sh = nodes.len() as u32;
            nodes.push(node(&format!("shin_{side}"), Some(th), [0.0, 0.0, -0.40], UPRIGHT));
            let ft = nodes.len() as u32;
            nodes.push(node(&format!("foot_{side}"), Some(sh), [0.0, 0.0, -0.40], UPRIGHT));
            let to = nodes.len() as u32;
            nodes.push(node(&format!("toe_{side}"), Some(ft), [0.0, sy * 0.12, -0.05], UPRIGHT));
            foot_joints.push((ft, to, sx * sign * 0.10));
        }

        let mut skel = build_skeleton_from_nodes(nodes, vec![]);
        for (ft, to, x) in foot_joints {
            for &(j, dy) in &[(ft as u16, -0.04 * sy), (ft as u16, 0.04 * sy), (to as u16, 0.14 * sy)] {
                skel.rest_places.push([x, dy, z_offset]);
                skel.rest_normals.push([0.0, 0.0, -1.0]);
                skel.weights.push(rendom_mesh::SkinWeight {
                    joints: [j, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
        skel
    };

    // 1. Source walks forward along -Y with grounded stance and straight knees.
    let mut src = make_biped(false, 0.0, true);
    let p_node = node_index(&src, "pelvis") as u32;
    let times: Vec<f32> = (0..=24).map(|i| i as f32 / 24.0).collect();
    let p_trans: Vec<Vec3> = times.iter().map(|&t| [0.0, -0.40 * t, 0.90]).collect();
    src.clips.push(Clip {
        name: "walk".into(),
        duration: 1.0,
        channels: vec![Channel {
            node: p_node,
            interpolation: Interpolation::Linear,
            times: times.clone(),
            values: Track::Translation(p_trans),
        }],
    });

    // 2. Opposite-facing target (+Y forward, no root bone, centered origin with feet at Z = -0.88).
    let tgt = make_biped(true, -0.88, false);
    let map = RetargetMap::build(&src, &tgt, None).unwrap();
    assert!(
        (map.facing_yaw_deg.abs() - 180.0).abs() < 2.0,
        "expected ~180 deg facing yaw alignment, got {}",
        map.facing_yaw_deg
    );
    assert!(
        (map.target_hip_height - 0.90).abs() < 0.02,
        "expected target hip height ~0.90 m (not 0.02 m from origin!), got {}",
        map.target_hip_height
    );
    assert!(
        (map.hip_height_ratio - 1.0).abs() < 0.03,
        "expected hip height ratio ~1.0, got {}",
        map.hip_height_ratio
    );

    let session = RetargetSession::new(src.clone(), tgt.clone(), &map, 0).unwrap();
    let metrics = session.measure(&map, 24.0);
    let verdict = session.judge(&metrics, 24.0);
    assert!(verdict.accepted, "opposite-facing target should pass cleanly: {verdict:?}");
    // Verify target walked FORWARD in its own +Y facing direction!
    let w0 = session.node_worlds_at(0.0, false);
    let w1 = session.node_worlds_at(1.0, false);
    let tp = node_index(&tgt, "pelvis");
    let dy = pos(&w1[tp])[1] - pos(&w0[tp])[1];
    assert!(dy > 0.25, "opposite-facing target must walk forward (+Y), got dy={dy:.3}");

    // 3. Self-judging refusal: floating + permanently crouched walk MUST be refused!
    let mut bad = make_biped(false, 0.0, false);
    let bp = node_index(&bad, "pelvis") as u32;
    let b_tl = node_index(&bad, "thigh_L") as u32;
    let b_sl = node_index(&bad, "shin_L") as u32;
    let b_tr = node_index(&bad, "thigh_R") as u32;
    let b_sr = node_index(&bad, "shin_R") as u32;
    // Lift pelvis +0.18 m off ground AND bend both knees permanently by 45 deg while translating 0.6 m.
    let q_thigh = turn_around([1.0, 0.0, 0.0], 22.5_f32.to_radians());
    let q_shin = turn_around([1.0, 0.0, 0.0], -45.0_f32.to_radians());
    bad.clips.push(Clip {
        name: "bad_walk".into(),
        duration: 1.0,
        channels: vec![
            Channel {
                node: bp,
                interpolation: Interpolation::Linear,
                times: times.clone(),
                values: Track::Translation(times.iter().map(|&t| [0.0, -0.60 * t, 1.08]).collect()),
            },
            Channel { node: b_tl, interpolation: Interpolation::Linear, times: vec![0.0, 1.0], values: Track::Rotation(vec![q_thigh; 2]) },
            Channel { node: b_sl, interpolation: Interpolation::Linear, times: vec![0.0, 1.0], values: Track::Rotation(vec![q_shin; 2]) },
            Channel { node: b_tr, interpolation: Interpolation::Linear, times: vec![0.0, 1.0], values: Track::Rotation(vec![q_thigh; 2]) },
            Channel { node: b_sr, interpolation: Interpolation::Linear, times: vec![0.0, 1.0], values: Track::Rotation(vec![q_shin; 2]) },
        ],
    });
    let bad_verdict = audit_clip_motion(&bad, 0, 24.0, None);
    assert!(!bad_verdict.accepted, "floating crouched walk must be refused: {bad_verdict:?}");
    assert!(
        bad_verdict.issues.iter().any(|i| i.kind == "floating"),
        "must catch floating: {:?}",
        bad_verdict.issues
    );
    assert!(
        bad_verdict.issues.iter().any(|i| i.kind == "crouching_knees"),
        "must catch crouching knees: {:?}",
        bad_verdict.issues
    );
}

#[test]
fn hand_palm_frame_alignment_and_relax_hands_curl_unmapped_fingers() {
    // Source: T-pose arm (+X left, -X right) without finger bones, lowered to sides in clip.
    let src_nodes = vec![
        node("pelvis", None, [0.0, 0.0, 0.90], UPRIGHT),
        node("chest", Some(0), [0.0, 0.0, 0.45], UPRIGHT),
        node("upper_arm_L", Some(1), [0.18, 0.0, 0.0], UPRIGHT),
        node("forearm_L", Some(2), [0.28, 0.0, 0.0], UPRIGHT),
        node("hand_L", Some(3), [0.24, 0.0, 0.0], UPRIGHT),
        node("upper_arm_R", Some(1), [-0.18, 0.0, 0.0], UPRIGHT),
        node("forearm_R", Some(5), [-0.28, 0.0, 0.0], UPRIGHT),
        node("hand_R", Some(6), [-0.24, 0.0, 0.0], UPRIGHT),
    ];
    // Lower left arm 85 deg downward around Y (facing -Y -> left = +X, arm drops toward -Z with palm inward -X).
    let q_drop_l = turn_around([0.0, 1.0, 0.0], 85.0_f32.to_radians());
    let src = build_skeleton_from_nodes(
        src_nodes,
        vec![Clip {
            name: "walk".into(),
            duration: 0.5,
            channels: vec![Channel {
                node: 2,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5],
                values: Track::Rotation(vec![q_drop_l, q_drop_l]),
            }],
        }],
    );

    // Target: hanging arms (-Z) with a supinated (palm-forward) twisted left hand AND finger bones!
    let tgt_nodes = vec![
        node("pelvis", None, [0.0, 0.0, 0.90], UPRIGHT),
        node("chest", Some(0), [0.0, 0.0, 0.45], UPRIGHT),
        node("upper_arm_L", Some(1), [0.18, 0.0, 0.0], UPRIGHT),
        node("forearm_L", Some(2), [0.0, 0.0, -0.28], UPRIGHT),
        node("hand_L", Some(3), [0.0, 0.0, -0.24], UPRIGHT),
        // Supinated rest pose: index is +X (outward), pinky is -X (inward) -> palm faces forward (-Y) instead of inward (-X).
        node("index_01_L", Some(4), [0.025, 0.0, -0.09], UPRIGHT),
        node("index_02_L", Some(5), [0.0, 0.0, -0.03], UPRIGHT),
        node("middle_01_L", Some(4), [0.0, 0.0, -0.095], UPRIGHT),
        node("middle_02_L", Some(7), [0.0, 0.0, -0.032], UPRIGHT),
        node("pinky_01_L", Some(4), [-0.025, 0.0, -0.085], UPRIGHT),
        node("pinky_02_L", Some(9), [0.0, 0.0, -0.025], UPRIGHT),
        node("upper_arm_R", Some(1), [-0.18, 0.0, 0.0], UPRIGHT),
        node("forearm_R", Some(11), [0.0, 0.0, -0.28], UPRIGHT),
        node("hand_R", Some(12), [0.0, 0.0, -0.24], UPRIGHT),
    ];
    let tgt = build_skeleton_from_nodes(tgt_nodes, vec![]);

    let mut map = RetargetMap::build(&src, &tgt, None).unwrap();
    // 1. Default: unmapped fingers stay strictly at bind; palm aligns inward toward thigh!
    let sess_flat = RetargetSession::new(src.clone(), tgt.clone(), &map, 0).unwrap();
    let w_flat = sess_flat.node_worlds_at(0.25, false);
    let p_idx = pos(&w_flat[5]);
    let p_pnk = pos(&w_flat[9]);
    let rad = sub(p_idx, p_pnk);
    // Facing -Y: index should be ahead of pinky (`rad.y < 0`) -> palm faces inward toward thigh (-X)!
    assert!(
        rad[1] < -0.02,
        "palm-frame alignment should orient index forward (-Y) so palm faces thigh, got index-pinky={rad:?}"
    );

    // 2. With `relax_hands: true`: unmapped fingers curl cleanly inward toward the palm!
    map.ik.relax_hands = true;
    let sess_relax = RetargetSession::new(src, tgt, &map, 0).unwrap();
    let w_relax = sess_relax.node_worlds_at(0.25, false);
    let tip_flat = pos(&w_flat[8]);
    let tip_relax = pos(&w_relax[8]);
    assert!(
        dist(tip_flat, tip_relax) > 0.008,
        "relax_hands should curl middle_02_L noticeably inward (delta={:.4} m)",
        dist(tip_flat, tip_relax)
    );
}

#[test]
fn trunk_roll_verdict_refuses_sideways_lean_and_standing_feet_never_hook_above_30_deg() {
    use rendom_mesh::audit_clip_motion;
    // 1. Standalone `retarget check` (`audit_clip_motion`) MUST refuse a walk whose pelvis->neck
    //    trunk leans sideways by 8 deg toward the end!
    let mut leaning = build_skeleton_from_nodes(
        vec![
            node("pelvis", None, [0.0, 0.0, 0.90], UPRIGHT),
            node("spine_lower", Some(0), [0.0, 0.0, 0.25], UPRIGHT),
            node("neck", Some(1), [0.0, 0.0, 0.35], UPRIGHT),
            node("thigh_L", Some(0), [0.10, 0.0, 0.0], UPRIGHT),
            node("shin_L", Some(3), [0.0, 0.0, -0.45], UPRIGHT),
            node("foot_L", Some(4), [0.0, 0.0, -0.40], UPRIGHT),
            node("toe_L", Some(5), [0.0, -0.14, -0.05], UPRIGHT),
            node("thigh_R", Some(0), [-0.10, 0.0, 0.0], UPRIGHT),
            node("shin_R", Some(7), [0.0, 0.0, -0.45], UPRIGHT),
            node("foot_R", Some(8), [0.0, 0.0, -0.40], UPRIGHT),
            node("toe_R", Some(9), [0.0, -0.14, -0.05], UPRIGHT),
        ],
        vec![],
    );
    let times: Vec<f32> = (0..=24).map(|i| i as f32 / 24.0).collect();
    // Roll spine_lower from 0 deg to 8 deg sideways around forward (-Y) axis.
    let rolls: Vec<Turn> = times
        .iter()
        .map(|&t| turn_around([0.0, -1.0, 0.0], (8.0 * t).to_radians()))
        .collect();
    leaning.clips.push(Clip {
        name: "lean_walk".into(),
        duration: 1.0,
        channels: vec![Channel {
            node: 1,
            interpolation: Interpolation::Linear,
            times: times.clone(),
            values: Track::Rotation(rolls),
        }],
    });
    let verdict = audit_clip_motion(&leaning, 0, 24.0, None);
    assert!(
        !verdict.accepted && verdict.issues.iter().any(|i| i.kind == "trunk_lean"),
        "retarget check must refuse trunk sideways lean > 2 deg: {verdict:?}"
    );
    assert!(
        verdict.max_trunk_roll_error_deg.unwrap_or(0.0) > 2.5,
        "expected trunk roll drift > 2.5 deg, got {:?}",
        verdict.max_trunk_roll_error_deg
    );

    // 2. High-ankle standing target (foot->toe at -52 deg) retargeted from low-ankle source
    //    (foot->toe at -10 deg) MUST calibrate foot_pitch cleanly so flat stance stays flat
    //    (never pitching the shoe +42 deg up like a hook even without plants!).
    let mut src = build_skeleton_from_nodes(
        vec![
            node("pelvis", None, [0.0, 0.0, 0.90], UPRIGHT),
            node("spine_lower", Some(0), [0.0, 0.0, 0.25], UPRIGHT),
            node("neck", Some(1), [0.0, 0.0, 0.35], UPRIGHT),
            node("thigh_L", Some(0), [0.10, 0.0, 0.0], UPRIGHT),
            node("shin_L", Some(3), [0.0, 0.0, -0.45], UPRIGHT),
            node("foot_L", Some(4), [0.0, 0.0, -0.42], UPRIGHT),
            node("toe_L", Some(5), [0.0, -0.14, -0.025], UPRIGHT),
            node("thigh_R", Some(0), [-0.10, 0.0, 0.0], UPRIGHT),
            node("shin_R", Some(7), [0.0, 0.0, -0.45], UPRIGHT),
            node("foot_R", Some(8), [0.0, 0.0, -0.42], UPRIGHT),
            node("toe_R", Some(9), [0.0, -0.14, -0.025], UPRIGHT),
        ],
        vec![],
    );
    src.clips.push(Clip {
        name: "stand".into(),
        duration: 0.5,
        channels: vec![Channel {
            node: 0,
            interpolation: Interpolation::Linear,
            times: vec![0.0, 0.5],
            values: Track::Translation(vec![[0.0, 0.0, 0.90], [0.0, 0.0, 0.90]]),
        }],
    });
    let tgt = build_skeleton_from_nodes(
        vec![
            node("pelvis", None, [0.0, 0.0, 0.90], UPRIGHT),
            node("spine_lower", Some(0), [0.0, 0.0, 0.25], UPRIGHT),
            node("neck", Some(1), [0.0, 0.0, 0.35], UPRIGHT),
            node("thigh_L", Some(0), [0.10, 0.0, 0.0], UPRIGHT),
            node("shin_L", Some(3), [0.0, 0.0, -0.40], UPRIGHT),
            node("foot_L", Some(4), [0.0, 0.0, -0.38], UPRIGHT),
            node("toe_L", Some(5), [0.0, -0.09, -0.115], UPRIGHT),
            node("thigh_R", Some(0), [-0.10, 0.0, 0.0], UPRIGHT),
            node("shin_R", Some(7), [0.0, 0.0, -0.40], UPRIGHT),
            node("foot_R", Some(8), [0.0, 0.0, -0.38], UPRIGHT),
            node("toe_R", Some(9), [0.0, -0.09, -0.115], UPRIGHT),
        ],
        vec![],
    );
    let map = RetargetMap::build(&src, &tgt, None).unwrap();
    let sess = RetargetSession::new(src, tgt, &map, 0).unwrap();
    let m = sess.measure(&map, 24.0);
    let pitch = m.left_leg.unwrap().foot_pitch_degrees;
    assert!(
        pitch < -35.0,
        "high-ankle standing target must auto-calibrate negative foot_pitch to cancel rest offset, got {pitch:.2} deg"
    );
}
