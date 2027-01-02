//! Pure-Rust IK solver tests: Analytic 2-Bone IK, Multi-Bone FABRIK, Look-At IK,
//! world<->local pinning, bit-identical FK when weight=0, NaN safety, and structured errors.

use rendom_core::math::{UPRIGHT, Vec3, dot, normalize, sub, turn_around};
use rendom_mesh::{
    BoneMatrix, BoneNode, Channel, Clip, ClipSample, IDENTITY_BONE, IkConstraint, Interpolation, Joint, Skeleton, Track,
    invert_rigid, mesh_to_world_point, world_to_mesh_point,
};

fn pos(m: &BoneMatrix) -> Vec3 {
    [m[0][3], m[1][3], m[2][3]]
}

fn dist(a: Vec3, b: Vec3) -> f32 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

fn mat3_mul(m: &BoneMatrix, v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn all_finite(bones: &[BoneMatrix]) -> bool {
    bones.iter().all(|b| b.iter().flatten().all(|x| x.is_finite()))
}

fn bit_identical(a: &[BoneMatrix], b: &[BoneMatrix]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(ma, mb)| {
            ma.iter()
                .flatten()
                .zip(mb.iter().flatten())
                .all(|(x, y)| x.to_bits() == y.to_bits())
        })
}

/// Builds a humanoid-like skeleton with:
/// - `hips` (0) at `[0, 0, 1.0]`
///   - `thigh_l` (1) at `[-0.1, 0, 0]` -> world `[-0.1, 0, 1.0]`
///     - `shin_l` (2) at `[0, 0, -0.5]` -> world `[-0.1, 0, 0.5]`
///       - `foot_l` (3) at `[0, 0, -0.5]` -> world `[-0.1, 0, 0.0]`
///         - `toe_l` (4) at `[0, -0.15, 0]` -> world `[-0.1, -0.15, 0.0]`
///   - `spine_1` (5) at `[0, 0, 0.25]`
///     - `spine_2` (6) at `[0, 0, 0.25]`
///       - `neck` (7) at `[0, 0, 0.25]`
///         - `head` (8) at `[0, 0, 0.20]`
///           - `head_tip` (9) at `[0, 0, 0.20]`
/// And an animated clip rotating `thigh_l` and `head`.
fn humanoid_skeleton() -> Skeleton {
    let nodes = vec![
        BoneNode { name: "hips".into(), parent: None, translation: [0.0, 0.0, 1.0], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "thigh_l".into(), parent: Some(0), translation: [-0.1, 0.0, 0.0], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "shin_l".into(), parent: Some(1), translation: [0.0, 0.0, -0.5], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "foot_l".into(), parent: Some(2), translation: [0.0, 0.0, -0.5], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "toe_l".into(), parent: Some(3), translation: [0.0, -0.15, 0.0], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "spine_1".into(), parent: Some(0), translation: [0.0, 0.0, 0.25], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "spine_2".into(), parent: Some(5), translation: [0.0, 0.0, 0.25], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "neck".into(), parent: Some(6), translation: [0.0, 0.0, 0.25], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "head".into(), parent: Some(7), translation: [0.0, 0.0, 0.20], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "head_tip".into(), parent: Some(8), translation: [0.0, 0.0, 0.20], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
    ];
    // Compute bind worlds for inverse_bind matrices.
    let mut skel = Skeleton {
        nodes: nodes.clone(),
        joints: Vec::new(),
        rest_places: Vec::new(),
        rest_normals: Vec::new(),
        weights: Vec::new(),
        clips: Vec::new(),
        skin_mode: Default::default(),
    };
    let rest_worlds = skel.node_worlds_with_ik(None, 0.0, true, &[]);
    skel.joints = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| Joint {
            name: n.name.clone(),
            node: i as u32,
            inverse_bind: invert_rigid(&rest_worlds[i]),
        })
        .collect();
    skel.clips.push(Clip {
        name: "walk".into(),
        duration: 1.0,
        channels: vec![
            Channel {
                node: 1,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![
                    turn_around([1.0, 0.0, 0.0], -0.2),
                    turn_around([1.0, 0.0, 0.0], 0.35),
                    turn_around([1.0, 0.0, 0.0], -0.2),
                ]),
            },
            Channel {
                node: 2,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 0.5, 1.0],
                values: Track::Rotation(vec![
                    turn_around([1.0, 0.0, 0.0], 0.15),
                    turn_around([1.0, 0.0, 0.0], 0.45),
                    turn_around([1.0, 0.0, 0.0], 0.15),
                ]),
            },
        ],
    });
    skel
}

/// Builds a 5-node (4-segment) vertical arm/tentacle chain of length 2.0 m (0.5 m per segment).
fn four_bone_chain_skeleton() -> Skeleton {
    let nodes = vec![
        BoneNode { name: "b0".into(), parent: None, translation: [0.0, 0.0, 0.0], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "b1".into(), parent: Some(0), translation: [0.0, 0.0, 0.5], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "b2".into(), parent: Some(1), translation: [0.0, 0.0, 0.5], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "b3".into(), parent: Some(2), translation: [0.0, 0.0, 0.5], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "b4".into(), parent: Some(3), translation: [0.0, 0.0, 0.5], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
    ];
    let mut skel = Skeleton {
        nodes: nodes.clone(),
        joints: Vec::new(),
        rest_places: Vec::new(),
        rest_normals: Vec::new(),
        weights: Vec::new(),
        clips: Vec::new(),
        skin_mode: Default::default(),
    };
    let rest_worlds = skel.node_worlds_with_ik(None, 0.0, true, &[]);
    skel.joints = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| Joint {
            name: n.name.clone(),
            node: i as u32,
            inverse_bind: invert_rigid(&rest_worlds[i]),
        })
        .collect();
    skel
}

#[test]
fn mixed_clips_blend_local_pose_before_composing_the_hierarchy() {
    let mut skeleton = four_bone_chain_skeleton();
    skeleton.nodes[4].matrix = Some([
        [1.0, 0.0, 0.0, 0.0],
        [0.25, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.5, 1.0],
    ]);
    for (i, end) in [2.0, 4.0, 6.0, 8.0].into_iter().enumerate() {
        let duration = (i + 1) as f32;
        skeleton.clips.push(Clip {
            name: format!("clip_{i}"),
            duration,
            channels: vec![Channel {
                node: 0,
                interpolation: Interpolation::Linear,
                times: vec![0.0, duration],
                values: Track::Translation(vec![[0.0; 3], [end, 0.0, 0.0]]),
            }],
        });
    }
    let samples = [
        ClipSample { clip: 0, time: 1.25, weight: 1.0 },
        ClipSample { clip: 1, time: 2.5, weight: 2.0 },
        ClipSample { clip: 2, time: 3.75, weight: 3.0 },
        ClipSample { clip: 3, time: 5.0, weight: 4.0 },
    ];
    let (locals, worlds) = skeleton.mix(&samples, true);
    assert!((worlds[4][3][0] - 1.5).abs() < 1e-6);
    assert_eq!(worlds[4][3][2], 2.0);
    assert_eq!(locals[4][1][0], 0.25);
    let bones = skeleton.worlds_to_skin_bones(&worlds);
    assert!((bones[4][0][3] - 1.5).abs() < 1e-6);

    let (_, worlds) = skeleton.mix(&samples, false);
    assert!((worlds[4][3][0] - 6.0).abs() < 1e-6);
}

#[test]
fn two_bone_reaches_target_and_enforces_pole_vector() {
    let skel = humanoid_skeleton();
    let target = [-0.1, -0.35, 0.25];

    // Pole in front (-Y): knee must bend toward -Y.
    let mut c_front = IkConstraint::two_bone("foot_l", target);
    c_front.pole = Some([-0.1, -1.5, 0.5]);
    let r_front = skel.resolve_ik(&c_front).unwrap();
    let worlds_front = skel.node_worlds_with_ik(Some(0), 0.25, true, &[r_front]);
    let foot_front = pos(&worlds_front[3]);
    let knee_front = pos(&worlds_front[2]);
    let hip_front = pos(&worlds_front[1]);
    let err_front = dist(foot_front, target);
    assert!(err_front < 1e-4, "2-bone foot error {err_front} m exceeds 0.1 mm");
    assert!((dist(hip_front, knee_front) - 0.5).abs() < 1e-5, "thigh length changed");
    assert!((dist(knee_front, foot_front) - 0.5).abs() < 1e-5, "shin length changed");
    assert!(knee_front[1] < -0.25, "knee should bend toward -Y pole, got {knee_front:?}");

    // Flip pole to back (+Y): knee must bend toward +Y while foot still hits exact target!
    let mut c_back = IkConstraint::two_bone("foot_l", target);
    c_back.pole = Some([-0.1, 1.5, 0.5]);
    let r_back = skel.resolve_ik(&c_back).unwrap();
    let worlds_back = skel.node_worlds_with_ik(Some(0), 0.25, true, &[r_back]);
    let foot_back = pos(&worlds_back[3]);
    let knee_back = pos(&worlds_back[2]);
    assert!(dist(foot_back, target) < 1e-4, "back-pole foot error {}", dist(foot_back, target));
    assert!(knee_back[1] > 0.0, "knee should bend toward +Y pole, got {knee_back:?}");

    // Downstream child (toe_l) must follow foot_l rigidly at 0.15 m distance.
    let toe_front = pos(&worlds_front[4]);
    assert!((dist(foot_front, toe_front) - 0.15).abs() < 1e-5, "toe detached from foot");
}

#[test]
fn two_bone_unreachable_and_degenerate_targets_clamp_without_nan() {
    let skel = humanoid_skeleton();
    let hip = [-0.1, 0.0, 1.0];

    // Far unreachable target (10 m away; limb total length = 1.0 m -> clamped to 0.999 m).
    let far_target = [-0.1, -8.0, -5.0];
    let mut c_far = IkConstraint::two_bone("foot_l", far_target);
    c_far.pole = Some([-0.1, -1.0, 0.5]);
    let r_far = skel.resolve_ik(&c_far).unwrap();
    let bones_far = skel.pose_with_ik(Some(0), 0.3, &[r_far.clone()]);
    assert!(all_finite(&bones_far), "unreachable target produced NaN/Inf");
    let worlds_far = skel.node_worlds_with_ik(Some(0), 0.3, true, &[r_far]);
    let reach = dist(hip, pos(&worlds_far[3]));
    assert!((reach - 0.999).abs() < 1e-3, "expected soft reach ~0.999 m, got {reach}");

    // Target coincident with hip origin (zero distance).
    let c_zero = IkConstraint::two_bone("foot_l", hip);
    let r_zero = skel.resolve_ik(&c_zero).unwrap();
    let bones_zero = skel.pose_with_ik(None, 0.0, &[r_zero]);
    assert!(all_finite(&bones_zero), "zero-distance target produced NaN/Inf");

    // NaN target is ignored safely without poisoning bones.
    let c_nan = IkConstraint::two_bone("foot_l", [f32::NAN, 0.0, 0.0]);
    let r_nan = skel.resolve_ik(&c_nan).unwrap();
    let bones_nan = skel.pose_with_ik(Some(0), 0.2, &[r_nan]);
    assert!(all_finite(&bones_nan), "NaN target poisoned skeleton");
}

#[test]
fn weight_zero_and_empty_constraints_are_bit_identical_to_fk() {
    let skel = humanoid_skeleton();
    let fk_clip = skel.pose_at(Some(0), 0.37);
    let fk_rest = skel.pose_at(None, 0.0);

    // Empty constraints -> bit-identical.
    assert!(bit_identical(&fk_clip, &skel.pose_with_ik(Some(0), 0.37, &[])));
    assert!(bit_identical(&fk_rest, &skel.pose_with_ik(None, 0.0, &[])));

    // Weight = 0 constraints of every kind -> bit-identical.
    let mut c1 = IkConstraint::two_bone("foot_l", [-0.1, -0.4, 0.3]);
    c1.weight = 0.0;
    let mut c2 = IkConstraint::fabrik("head_tip", [0.4, -0.3, 1.5]);
    c2.weight = 0.0;
    let mut c3 = IkConstraint::look_at("head", [1.0, -1.0, 2.0]);
    c3.weight = 0.0;
    let resolved = vec![
        skel.resolve_ik(&c1).unwrap(),
        skel.resolve_ik(&c2).unwrap(),
        skel.resolve_ik(&c3).unwrap(),
    ];
    assert!(bit_identical(&fk_clip, &skel.pose_with_ik(Some(0), 0.37, &resolved)));
    assert!(bit_identical(&fk_rest, &skel.pose_with_ik(None, 0.0, &resolved)));

    // Intermediate weight = 0.5 smoothly interpolates between FK and full IK.
    c1.weight = 0.5;
    let r_half = skel.resolve_ik(&c1).unwrap();
    c1.weight = 1.0;
    let r_full = skel.resolve_ik(&c1).unwrap();
    let w_fk = pos(&skel.node_worlds_with_ik(Some(0), 0.37, true, &[])[3]);
    let w_half = pos(&skel.node_worlds_with_ik(Some(0), 0.37, true, &[r_half])[3]);
    let w_full = pos(&skel.node_worlds_with_ik(Some(0), 0.37, true, &[r_full])[3]);
    assert!(dist(w_half, w_full) < dist(w_fk, w_full), "weight=0.5 should move toward target");
    assert!(dist(w_half, w_fk) > 1e-3, "weight=0.5 should depart from FK");
}

#[test]
fn world_to_local_pinning_holds_world_position_under_actor_translation_and_rotation() {
    let skel = humanoid_skeleton();
    let mesh_middle = [0.0, 0.0, 1.0];
    let mesh_size = [0.6, 0.4, 2.0];
    // Actor scaled to 1.8 m tall, translated and rotated by 42 degrees around Z.
    let actor_middle = [3.5, -2.2, 0.9];
    let actor_turn = turn_around([0.0, 0.0, 1.0], 42.0_f32.to_radians());
    let actor_size = [0.54, 0.36, 1.8];

    // Pin the left foot at a fixed world step coordinate while walking clip plays.
    let world_step = [3.4, -2.5, 0.2];
    let world_pole = [3.0, -3.5, 0.6];

    for t in [0.0_f32, 0.25, 0.5, 0.75] {
        let local_target = world_to_mesh_point(world_step, actor_middle, actor_turn, actor_size, mesh_middle, mesh_size);
        let local_pole = world_to_mesh_point(world_pole, actor_middle, actor_turn, actor_size, mesh_middle, mesh_size);
        let mut c = IkConstraint::two_bone("foot_l", local_target);
        c.pole = Some(local_pole);
        let r = skel.resolve_ik(&c).unwrap();
        let worlds = skel.node_worlds_with_ik(Some(0), t, true, &[r]);
        let solved_mesh = pos(&worlds[3]);
        let solved_world = mesh_to_world_point(solved_mesh, actor_middle, actor_turn, actor_size, mesh_middle, mesh_size);
        let err = dist(solved_world, world_step);
        assert!(err < 5e-4, "world-space foot pin error {err} m at t={t} exceeds 0.5 mm");
    }
}

#[test]
fn fabrik_converges_on_four_bone_chain_and_handles_unreachable() {
    let skel = four_bone_chain_skeleton();
    // Reachable target in 3D space (distance ~1.31 m < 2.0 m total reach).
    let target = [0.75, -0.65, 0.85];
    let mut c = IkConstraint::fabrik("b4", target);
    c.root = Some("b0".into());
    c.pole = Some([0.0, -2.0, 1.0]);
    let r = skel.resolve_ik(&c).unwrap();
    let worlds = skel.node_worlds_with_ik(None, 0.0, true, &[r]);
    let tip = pos(&worlds[4]);
    let err = dist(tip, target);
    assert!(err < 5e-4, "FABRIK 4-bone error {err} m exceeds 0.5 mm (tip={tip:?})");
    // Verify every segment kept its exact 0.5 m length.
    for i in 0..4 {
        let l = dist(pos(&worlds[i]), pos(&worlds[i + 1]));
        assert!((l - 0.5).abs() < 1e-4, "segment {i} length drifted to {l}");
    }

    // Collinear fold-down target directly along rest axis (singularity test).
    let fold_target = [0.0, 0.0, 0.9];
    let mut c_fold = IkConstraint::fabrik("b4", fold_target);
    c_fold.pole = Some([0.0, -1.0, 0.5]);
    let r_fold = skel.resolve_ik(&c_fold).unwrap();
    let w_fold = skel.node_worlds_with_ik(None, 0.0, true, &[r_fold]);
    let err_fold = dist(pos(&w_fold[4]), fold_target);
    assert!(err_fold < 5e-4, "FABRIK collinear fold error {err_fold} m exceeds 0.5 mm");

    // Unreachable target stretches cleanly without NaN.
    let c_far = IkConstraint::fabrik("b4", [5.0, -5.0, 5.0]);
    let r_far = skel.resolve_ik(&c_far).unwrap();
    let bones_far = skel.pose_with_ik(None, 0.0, &[r_far]);
    assert!(all_finite(&bones_far), "FABRIK unreachable produced NaN/Inf");
}

#[test]
fn look_at_aims_accurately_stabilizes_up_and_respects_max_angle() {
    let skel = humanoid_skeleton();
    let head_origin = [0.0, 0.0, 1.95];

    // Target 35 deg right and slightly up (well within default 75 deg cone).
    let target = [0.7, -1.0, 2.2];
    let c = IkConstraint::look_at("head", target);
    let r = skel.resolve_ik(&c).unwrap();
    let worlds = skel.node_worlds_with_ik(None, 0.0, true, &[r]);
    let aimed = normalize(mat3_mul(&worlds[8], [0.0, -1.0, 0.0]));
    let expected = normalize(sub(target, head_origin));
    let deg_err = dot(aimed, expected).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(deg_err < 0.1, "Look-At aim error {deg_err} deg exceeds 0.1 deg");

    // Up-axis stabilization: head's local +Z should stay upright (positive Z, minimal roll).
    let head_up = normalize(mat3_mul(&worlds[8], [0.0, 0.0, 1.0]));
    let head_right = normalize(mat3_mul(&worlds[8], [1.0, 0.0, 0.0]));
    assert!(head_up[2] > 0.9, "head up rolled unexpectedly: {head_up:?}");
    assert!(head_right[2].abs() < 1e-4, "head right axis should stay horizontal: {head_right:?}");

    // Target directly behind the character (180 deg) clamped to max_angle = 45 deg.
    let mut c_clamped = IkConstraint::look_at("head", [0.3, 2.0, 1.95]);
    c_clamped.max_angle_deg = 45.0;
    let r_clamped = skel.resolve_ik(&c_clamped).unwrap();
    let w_clamped = skel.node_worlds_with_ik(None, 0.0, true, &[r_clamped]);
    let aimed_clamped = normalize(mat3_mul(&w_clamped[8], [0.0, -1.0, 0.0]));
    let fk_front = [0.0, -1.0, 0.0];
    let turned_deg = dot(aimed_clamped, fk_front).clamp(-1.0, 1.0).acos().to_degrees();
    assert!((turned_deg - 45.0).abs() < 0.1, "expected 45 deg clamp, got {turned_deg} deg");
}

#[test]
fn invalid_bone_and_short_chain_return_structured_errors() {
    let skel = humanoid_skeleton();

    // Unknown bone name -> `ik.unknown_bone`, listing available bones & typo hint.
    let err = skel.resolve_ik(&IkConstraint::two_bone("fot_l", [0.0; 3])).unwrap_err();
    assert_eq!(err.code, "ik.unknown_bone");
    assert!(err.message.contains("foot_l"), "available bones missing: {}", err.message);
    assert!(err.next.contains("foot_l"), "nearest bone hint missing: {}", err.next);

    // Two-bone on root or child of root (< 2 ancestors) -> `ik.short_chain`.
    let err_root = skel.resolve_ik(&IkConstraint::two_bone("hips", [0.0; 3])).unwrap_err();
    assert_eq!(err_root.code, "ik.short_chain");
    let err_one = skel.resolve_ik(&IkConstraint::two_bone("thigh_l", [0.0; 3])).unwrap_err();
    assert_eq!(err_one.code, "ik.short_chain");

    // FABRIK with non-ancestor root -> `ik.short_chain`.
    let mut bad_fabrik = IkConstraint::fabrik("foot_l", [0.0; 3]);
    bad_fabrik.root = Some("head".into());
    let err_fab = skel.resolve_ik(&bad_fabrik).unwrap_err();
    assert_eq!(err_fab.code, "ik.short_chain");

    // FABRIK on root node with no parent -> `ik.short_chain`.
    let err_fab_root = skel.resolve_ik(&IkConstraint::fabrik("hips", [0.0; 3])).unwrap_err();
    assert_eq!(err_fab_root.code, "ik.short_chain");

    // Sanity check: IDENTITY_BONE untouched.
    assert_eq!(IDENTITY_BONE[0][0], 1.0);
}

fn arm_link_skeleton(side: &str, scale: f32) -> Skeleton {
    let sign = if side == "L" { -1.0 } else { 1.0 };
    let nodes = vec![
        BoneNode { name: "hips".into(), parent: None, translation: [0.0, 0.0, 0.95 * scale], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: "chest".into(), parent: Some(0), translation: [0.0, 0.0, 0.35 * scale], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: format!("clavicle_{side}"), parent: Some(1), translation: [sign * 0.06 * scale, 0.0, 0.06 * scale], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: format!("upper_arm_{side}"), parent: Some(2), translation: [sign * 0.12 * scale, 0.0, 0.0], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: format!("forearm_{side}"), parent: Some(3), translation: [0.0, 0.0, -0.28 * scale], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: format!("hand_{side}"), parent: Some(4), translation: [0.0, 0.0, -0.26 * scale], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
        BoneNode { name: format!("finger_{side}"), parent: Some(5), translation: [0.0, 0.0, -0.08 * scale], rotation: UPRIGHT, scale: [1.0; 3], matrix: None },
    ];
    let mut skel = Skeleton {
        nodes: nodes.clone(),
        joints: Vec::new(),
        rest_places: Vec::new(),
        rest_normals: Vec::new(),
        weights: Vec::new(),
        clips: Vec::new(),
        skin_mode: Default::default(),
    };
    let rest_w = skel.node_worlds_with_ik(None, 0.0, false, &[]);
    skel.joints = nodes.iter().enumerate().map(|(i, n)| Joint {
        name: n.name.clone(),
        node: i as u32,
        inverse_bind: invert_rigid(&rest_w[i]),
    }).collect();
    skel
}

#[test]
fn two_rig_hand_link_keeps_hands_together_and_pulls_shoulders() {
    use rendom_mesh::{HandLinkParams, RigTransform, solve_two_rig_hand_link_locals};

    let mut woman = arm_link_skeleton("L", 1.0);
    // Swing woman's left arm forward in front of her chest (-Y), away from the child behind her (+Y).
    woman.nodes[3].rotation = turn_around([1.0, 0.0, 0.0], -1.1);
    let child = arm_link_skeleton("R", 0.72);

    let chain_a = woman.resolve_hand_link("hand_L").unwrap();
    let chain_b = child.resolve_hand_link("hand_R").unwrap();
    assert!(chain_a.clavicle.is_some() && chain_a.chest.is_some());
    assert!(chain_b.clavicle.is_some() && chain_b.chest.is_some());

    let xf_a = RigTransform {
        actor_middle: [0.0, 0.0, 0.0],
        actor_turn: UPRIGHT,
        actor_size: [1.0, 1.0, 1.0],
        mesh_middle: [0.0, 0.0, 0.0],
        mesh_size: [1.0, 1.0, 1.0],
    };
    let xf_b = RigTransform {
        actor_middle: [-0.25, 0.45, 0.0],
        actor_turn: UPRIGHT,
        actor_size: [1.0, 1.0, 1.0],
        mesh_middle: [0.0, 0.0, 0.0],
        mesh_size: [1.0, 1.0, 1.0],
    };

    // Weight 0 must stay bit-identical to FK.
    let (mut la0, mut wa0) = woman.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);
    let (mut lb0, mut wb0) = child.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);
    let fk_a = woman.worlds_to_skin_bones(&wa0);
    let fk_b = child.worlds_to_skin_bones(&wb0);
    solve_two_rig_hand_link_locals(
        &woman, &mut la0, &mut wa0, &xf_a, chain_a,
        &child, &mut lb0, &mut wb0, &xf_b, chain_b,
        HandLinkParams { bias: 0.5, pull: 0.8, weight: 0.0 },
    );
    assert!(bit_identical(&fk_a, &woman.worlds_to_skin_bones(&wa0)));
    assert!(bit_identical(&fk_b, &child.worlds_to_skin_bones(&wb0)));

    let wpos = |m: &[[f64; 4]; 4]| [m[3][0], m[3][1], m[3][2]];

    // Before solving, woman's left hand is swung forward (-Y), far from child's right hand (+Y).
    let raw_ha = xf_a.to_world(wpos(&wa0[5]));
    let raw_hb = xf_b.to_world(wpos(&wb0[5]));
    let raw_dist = ((raw_ha[0] - raw_hb[0]).powi(2) + (raw_ha[1] - raw_hb[1]).powi(2) + (raw_ha[2] - raw_hb[2]).powi(2)).sqrt();
    assert!(raw_dist > 0.50, "control pose hands should start far apart, got {raw_dist}");

    // Solve at full weight.
    let raw_sh_a = xf_a.to_world(wpos(&wa0[3]));
    let raw_sh_b = xf_b.to_world(wpos(&wb0[3]));
    let (mut la, mut wa) = woman.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);
    let (mut lb, mut wb) = child.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);
    solve_two_rig_hand_link_locals(
        &woman, &mut la, &mut wa, &xf_a, chain_a,
        &child, &mut lb, &mut wb, &xf_b, chain_b,
        HandLinkParams { bias: 0.5, pull: 0.8, weight: 1.0 },
    );
    let solved_a = woman.worlds_to_skin_bones(&wa);
    let solved_b = child.worlds_to_skin_bones(&wb);
    assert!(all_finite(&solved_a) && all_finite(&solved_b));

    let ha = xf_a.to_world(wpos(&wa[5]));
    let hb = xf_b.to_world(wpos(&wb[5]));
    let hand_dist = ((ha[0] - hb[0]).powi(2) + (ha[1] - hb[1]).powi(2) + (ha[2] - hb[2]).powi(2)).sqrt();
    assert!(hand_dist < 0.03, "linked hands should meet within 3 cm (palm thickness), got {hand_dist} m");
    // Woman's hand must be behind her (+Y, toward child), not in front (-Y).
    assert!(ha[1] > 0.0, "woman's linked hand should stay behind her toward the child, got y={}", ha[1]);

    // Both shoulders must visibly respond to the pull.
    let sh_a = xf_a.to_world(wpos(&wa[3]));
    let sh_b = xf_b.to_world(wpos(&wb[3]));
    let move_a = ((sh_a[0] - raw_sh_a[0]).powi(2) + (sh_a[1] - raw_sh_a[1]).powi(2) + (sh_a[2] - raw_sh_a[2]).powi(2)).sqrt();
    let move_b = ((sh_b[0] - raw_sh_b[0]).powi(2) + (sh_b[1] - raw_sh_b[1]).powi(2) + (sh_b[2] - raw_sh_b[2]).powi(2)).sqrt();
    assert!(move_a > 0.005 && move_b > 0.005, "pull must move both shoulders: a={move_a}, b={move_b}");
}

#[test]
fn traveller_clips_describe_standing_and_alternating_contacts() {
    use rendom_mesh::{GaitRig, Mesh};
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/desert/traveller_far.glb");
    let mesh = Mesh::read(&path).unwrap();
    let skeleton = mesh.skeleton.unwrap();
    let rig = GaitRig::from_skeleton(&skeleton).unwrap();
    assert!(rig.forward[1] < -0.9);
    let measure = |name| rig.measure(&skeleton, skeleton.clip_index(name).unwrap()).unwrap();
    let stand = measure("stand");
    assert_eq!(stand.speed, 0.0);
    assert!(stand.contacts.iter().all(Vec::is_empty));
    let walk = measure("walk");
    assert_eq!(walk.duration, 4.0);
    assert!(walk.contacts.iter().all(|foot| foot.len() == 2), "{walk:?}");
    assert!(walk.speed > 0.4 && walk.speed < 1.3, "{walk:?}");
    assert!(walk.step_length > 0.4 && walk.step_length < 1.3, "{walk:?}");
    assert!(walk.max_joint_speed.is_finite() && walk.max_joint_speed > stand.max_joint_speed);
    let mut landings: Vec<_> = walk.contacts.iter().enumerate()
        .flat_map(|(foot, contacts)| contacts.iter().map(move |contact| (contact.lands, foot)))
        .collect();
    landings.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(landings.windows(2).all(|pair| pair[0].1 != pair[1].1));
}
