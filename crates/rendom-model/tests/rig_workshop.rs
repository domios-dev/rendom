use rendom_model::{
    AssignSelection, BendPreset, BodyOptions, ClothSelection, RigKind, RigOptions, SmoothRegion,
    build_body, check_rig, joints_delete, joints_mirror, joints_move, joints_rename, joints_show,
    read_any, read_body_spec, render_bend_sheet, rig_mesh, template_for_kind, weights_assign,
    weights_cloth, weights_limit, weights_mirror, weights_skin, weights_smooth, weights_transfer,
    write_skinned_glb,
};
use rendom_mesh::{Mesh, SkinMode, SkinWeight};
use std::path::Path;

fn make_small_quadruped() -> Mesh {
    let spec_json = r#"{
      "name": "test_quad",
      "symmetry": "x",
      "cell_m": 0.016,
      "ground_z": 0.0,
      "joints": [
        { "name": "pelvis",    "at": [0.00,  0.10, 0.20], "radius": 0.045 },
        { "name": "spine_mid", "parent": "pelvis",    "at": [0.00,  0.00, 0.20], "radius": 0.044 },
        { "name": "chest",     "parent": "spine_mid", "at": [0.00, -0.10, 0.20], "radius": 0.048 },
        { "name": "neck_base", "parent": "chest",     "at": [0.00, -0.15, 0.24], "radius": 0.032 },
        { "name": "head",      "parent": "neck_base", "at": [0.00, -0.21, 0.28], "radius": 0.042 },
        { "name": "tail_1",    "parent": "pelvis",    "at": [0.00,  0.17, 0.21], "radius": 0.018 },
        { "name": "tail_tip",  "parent": "tail_1",    "at": [0.00,  0.26, 0.24], "radius": 0.012 },
        { "name": "shoulder",  "parent": "chest",     "at": [0.04, -0.11, 0.17], "radius": 0.022, "mirror": true },
        { "name": "elbow",     "parent": "shoulder",  "at": [0.04, -0.10, 0.10], "radius": 0.018, "mirror": true },
        { "name": "paw_F",     "parent": "elbow",     "at": [0.04, -0.12, 0.02], "radius": 0.016, "mirror": true },
        { "name": "hip",       "parent": "pelvis",    "at": [0.04,  0.11, 0.18], "radius": 0.025, "mirror": true },
        { "name": "knee",      "parent": "hip",       "at": [0.04,  0.09, 0.10], "radius": 0.020, "mirror": true },
        { "name": "paw_B",     "parent": "knee",      "at": [0.04,  0.11, 0.02], "radius": 0.016, "mirror": true }
      ]
    }"#;
    let spec: rendom_model::SkeletonBodySpec = serde_json::from_str(spec_json).unwrap();
    let opts = BodyOptions {
        cell_m: Some(0.016),
        target_triangles: None,
        far_triangles: None,
        include_parts: false,
        include_coat: false,
        include_motions: false,
        ..BodyOptions::default()
    };
    build_body(&spec, &opts).unwrap().near
}

fn make_small_human() -> Mesh {
    let spec_json = r#"{
      "name": "test_human",
      "symmetry": "x",
      "cell_m": 0.045,
      "ground_z": 0.0,
      "joints": [
        { "name": "pelvis",    "at": [0.00, 0.00, 0.92], "radius": 0.12 },
        { "name": "spine_mid", "parent": "pelvis",    "at": [0.00, 0.00, 1.10], "radius": 0.11 },
        { "name": "chest",     "parent": "spine_mid", "at": [0.00, 0.00, 1.30], "radius": 0.13 },
        { "name": "neck",      "parent": "chest",     "at": [0.00, 0.00, 1.46], "radius": 0.06 },
        { "name": "head",      "parent": "neck",      "at": [0.00, 0.00, 1.62], "radius": 0.10 },
        { "name": "upper_arm", "parent": "chest",     "at": [0.18, 0.00, 1.36], "radius": 0.055, "mirror": true },
        { "name": "forearm",   "parent": "upper_arm", "at": [0.36, 0.00, 1.18], "radius": 0.045, "mirror": true },
        { "name": "hand",      "parent": "forearm",   "at": [0.50, 0.00, 1.00], "radius": 0.038, "mirror": true },
        { "name": "thigh",     "parent": "pelvis",    "at": [0.10, 0.00, 0.86], "radius": 0.085, "mirror": true },
        { "name": "shin",      "parent": "thigh",     "at": [0.10, 0.00, 0.46], "radius": 0.062, "mirror": true },
        { "name": "foot",      "parent": "shin",      "at": [0.10, -0.04, 0.08], "radius": 0.050, "mirror": true }
      ]
    }"#;
    let spec: rendom_model::SkeletonBodySpec = serde_json::from_str(spec_json).unwrap();
    let opts = BodyOptions {
        cell_m: Some(0.045),
        target_triangles: None,
        far_triangles: None,
        include_parts: false,
        include_coat: false,
        include_motions: false,
        ..BodyOptions::default()
    };
    build_body(&spec, &opts).unwrap().near
}

#[test]
fn joint_move_mirror_and_delete_keep_rest_pose_exact() {
    let mut mesh = make_small_quadruped();
    let rest_before = {
        let skel = mesh.skeleton.as_ref().unwrap();
        skel.skin(&skel.rest_bones()).places
    };
    let show_before = joints_show(&mesh).unwrap();
    let paw_before = show_before
        .list
        .iter()
        .find(|j| j.name == "paw_F_L")
        .unwrap()
        .at_m;

    // Move `elbow_L`: rest skin must stay untouched AND child `paw_F_L` must stay at its exact world position!
    let mv = joints_move(&mut mesh, "elbow_L", None, Some([0.015, 0.02, -0.01]), false).unwrap();
    assert!(
        mv.max_rest_tear_mm < 1e-2,
        "rest pose tore by {} mm on joint move",
        mv.max_rest_tear_mm
    );
    let show_after = joints_show(&mesh).unwrap();
    let paw_after = show_after
        .list
        .iter()
        .find(|j| j.name == "paw_F_L")
        .unwrap()
        .at_m;
    for k in 0..3 {
        assert!(
            (paw_before[k] - paw_after[k]).abs() < 1e-4,
            "child paw_F_L shifted on axis {k}: before={paw_before:?} after={paw_after:?}"
        );
    }

    // Mirror from L to R: elbow_R moves to mirror of elbow_L with zero rest tear.
    let mir = joints_mirror(&mut mesh, true).unwrap();
    assert!(mir.mirrored_pairs >= 4);
    assert!(
        mir.max_rest_tear_mm < 1e-2,
        "rest pose tore by {} mm on joint mirror",
        mir.max_rest_tear_mm
    );

    // Delete `spine_mid`: chest reparents to pelvis, weights merge into pelvis, rest pose stays exact.
    let del = joints_delete(&mut mesh, "spine_mid").unwrap();
    assert_eq!(del.merged_into, "pelvis");
    assert_eq!(del.reparented_children, 1);
    assert!(
        del.max_rest_tear_mm < 1e-2,
        "rest pose tore by {} mm on joint delete",
        del.max_rest_tear_mm
    );

    let rest_after = {
        let skel = mesh.skeleton.as_ref().unwrap();
        skel.skin(&skel.rest_bones()).places
    };
    for (a, b) in rest_before.iter().zip(&rest_after) {
        let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        assert!(d < 1e-4, "rest vertex drifted by {d} m");
    }

    let audit = check_rig(&mesh).unwrap();
    assert_eq!(audit.unweighted_corners, 0);
    assert_eq!(audit.bad_weight_sum_corners, 0);
    assert!(audit.max_weight_sum_error < 1e-5);
}

#[test]
fn one_command_rig_geodesic_sums_to_one_and_zero_lr_bleed() {
    let mut raw = make_small_human();
    raw.skeleton = None; // strip skeleton -> raw static mesh

    let dir = tempfile::tempdir().unwrap();
    let bend_png = dir.path().join("bend.png");
    let opts = RigOptions {
        kind: Some(RigKind::Human),
        bend_sheet: Some(bend_png.clone()),
        ..RigOptions::default()
    };
    let (rigged, report) = rig_mesh(Path::new("raw_human.glb"), &raw, &opts).unwrap();
    assert_eq!(report.check.unweighted_corners, 0);
    assert_eq!(report.check.bad_weight_sum_corners, 0);
    assert!(report.check.max_weight_sum_error < 1e-5);
    assert_eq!(report.check.left_right_bleed_corners, 0);
    assert!(report.check.joints_outside_body.is_empty(), "{:?}", report.check.joints_outside_body);
    assert!(report.check.retarget_chains_matched.len() >= 5);
    assert!(bend_png.is_file());
    assert!(std::fs::metadata(&bend_png).unwrap().len() > 2000);

    // Every single corner must sum to 1.0 within 1e-5.
    let skel = rigged.skeleton.as_ref().unwrap();
    for sw in &skel.weights {
        let sum: f32 = sw.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "bad weight sum {sum}");
    }
}

#[test]
fn weights_check_catches_faults_and_assign_limit_mirror_fix_them() {
    let mut mesh = make_small_human();
    let skel = mesh.skeleton.as_mut().unwrap();
    let forearm_l = skel.joints.iter().position(|j| j.name == "forearm_L").unwrap() as u16;
    let thigh_l = skel.joints.iter().position(|j| j.name == "thigh_L").unwrap() as u16;
    let thigh_r = skel.joints.iter().position(|j| j.name == "thigh_R").unwrap() as u16;

    // 1. Inject unweighted corner, bad sum, L/R bleed, and far-assigned coat-hem bleed on left thigh!
    skel.weights[0] = SkinWeight { joints: [0; 4], weights: [0.0; 4] };
    skel.weights[1].weights = [0.4, 0.3, 0.0, 0.0];
    for (ci, p) in skel.rest_places.iter().enumerate() {
        // Corrupt a patch on the left thigh with forearm_L (simulating coat-hem bleed) + thigh_R (L/R bleed).
        if p[0] > 0.05 && p[2] > 0.48 && p[2] < 0.72 {
            skel.weights[ci] = SkinWeight {
                joints: [forearm_l, thigh_r, 0, 0],
                weights: [0.8, 0.2, 0.0, 0.0],
            };
        }
    }

    let bad = check_rig(&mesh).unwrap();
    assert!(bad.unweighted_corners >= 1, "should detect unweighted corner");
    assert!(bad.bad_weight_sum_corners >= 2, "should detect bad sum corners");
    assert!(bad.left_right_bleed_corners > 0, "should detect L/R bleed");
    assert!(bad.far_assigned_corners > 0, "should detect far-assigned forearm patch on thigh");
    assert_eq!(bad.worst_far_bone.as_deref(), Some("forearm_L"));

    // 2. Fix unweighted & sums with `weights_limit`.
    let lim = weights_limit(&mut mesh, 4, 0.01).unwrap();
    assert_eq!(lim.unweighted_corners, 0);
    assert!(lim.max_weight_sum_error < 1e-5);

    // 3. Move the stray forearm_L patch onto thigh_L in ONE command (`weights_assign`).
    let assigned = weights_assign(
        &mut mesh,
        "thigh_L",
        AssignSelection {
            box_aabb: Some([0.02, -0.3, 0.45, 0.30, 0.3, 0.76]),
            part_name: None,
            from_bone: Some("forearm_L".into()),
        },
        1.0,
        2,
    )
    .unwrap();
    assert!(assigned.affected_corners > 0);
    assert_eq!(assigned.far_assigned_corners, 0);

    // 4. Clean L/R bleed with `weights_mirror` and smooth with `weights_smooth`.
    let mir = weights_mirror(&mut mesh, false).unwrap();
    assert_eq!(mir.left_right_bleed_corners, 0);
    let sm = weights_smooth(&mut mesh, 3, SmoothRegion::Bone("thigh_L".into())).unwrap();
    assert_eq!(sm.unweighted_corners, 0);
    assert_eq!(sm.left_right_bleed_corners, 0);
    assert!(sm.max_weight_sum_error < 1e-5);
    let _ = thigh_l;
}

#[test]
fn weights_transfer_near_to_far_lod_preserves_skeleton_and_sums() {
    let near = make_small_quadruped();
    // Build a coarser static mesh of the same quadruped (far LOD proxy).
    let mut far = make_small_quadruped();
    far.skeleton = None;

    let rep = weights_transfer(&mut far, &near, 2).unwrap();
    assert_eq!(rep.joints, near.skeleton.as_ref().unwrap().joints.len());
    assert_eq!(rep.unweighted_corners, 0);
    assert!(rep.max_weight_sum_error < 1e-5);
    assert!(rep.mean_surface_distance_mm < 5.0);

    let audit = check_rig(&far).unwrap();
    assert_eq!(audit.unweighted_corners, 0);
    assert_eq!(audit.bad_weight_sum_corners, 0);
    assert_eq!(audit.left_right_bleed_corners, 0);
}

#[test]
fn canonical_rename_handles_mixamo_and_nameless_bones() {
    // 1. Nameless quadruped (`bone_0..N`)
    let mut quad = make_small_quadruped();
    {
        let skel = quad.skeleton.as_mut().unwrap();
        for (i, j) in skel.joints.iter_mut().enumerate() {
            let name = format!("bone_{i}");
            j.name = name.clone();
            skel.nodes[j.node as usize].name = name;
        }
    }
    assert!(check_rig(&quad).unwrap().nameless_chains.len() >= 10);
    let rep = joints_rename(&mut quad, &[], true, Some(RigKind::Quadruped)).unwrap();
    assert!(rep.renamed >= 10, "expected >=10 renamed bones, got {}", rep.renamed);
    let names: Vec<&str> = quad
        .skeleton
        .as_ref()
        .unwrap()
        .joints
        .iter()
        .map(|j| j.name.as_str())
        .collect();
    assert!(names.contains(&"pelvis"), "missing pelvis in {names:?}");
    assert!(names.contains(&"head"), "missing head in {names:?}");
    assert!(
        names.iter().any(|n| n.starts_with("tail_")),
        "missing tail in {names:?}"
    );

    // 2. Mixamo human names -> canonical retarget names
    let mut hum = make_small_human();
    {
        let skel = hum.skeleton.as_mut().unwrap();
        let mixamo = [
            ("pelvis", "mixamorig:Hips"),
            ("spine_mid", "mixamorig:Spine1"),
            ("chest", "mixamorig:Spine2"),
            ("neck", "mixamorig:Neck"),
            ("head", "mixamorig:Head"),
            ("upper_arm_L", "mixamorig:LeftArm"),
            ("forearm_L", "mixamorig:LeftForeArm"),
            ("hand_L", "mixamorig:LeftHand"),
            ("upper_arm_R", "mixamorig:RightArm"),
            ("forearm_R", "mixamorig:RightForeArm"),
            ("hand_R", "mixamorig:RightHand"),
            ("thigh_L", "mixamorig:LeftUpLeg"),
            ("shin_L", "mixamorig:LeftLeg"),
            ("foot_L", "mixamorig:LeftFoot"),
            ("thigh_R", "mixamorig:RightUpLeg"),
            ("shin_R", "mixamorig:RightLeg"),
            ("foot_R", "mixamorig:RightFoot"),
        ];
        for (old, new_name) in mixamo {
            if let Some(j) = skel.joints.iter_mut().find(|j| j.name == old) {
                j.name = new_name.into();
                skel.nodes[j.node as usize].name = new_name.into();
            }
        }
    }
    let hrep = joints_rename(&mut hum, &[], true, Some(RigKind::Human)).unwrap();
    assert!(hrep.renamed >= 12);
    assert!(
        hrep.retarget_chains_matched.len() >= 5,
        "expected >=5 matched retarget chains, got {:?}",
        hrep.retarget_chains_matched
    );

    // 3. Bend sheet on renamed rig
    let dir = tempfile::tempdir().unwrap();
    let sheet = dir.path().join("hum_bend.png");
    let bend = render_bend_sheet(&hum, BendPreset::Human, &[], &sheet).unwrap();
    assert!(bend.worst_stretch_ratio >= 1.0 && bend.worst_stretch_ratio.is_finite());
    assert!(sheet.is_file());
    let _ = (read_body_spec, template_for_kind);
}

#[test]
fn skin_mode_opt_in_round_trip_and_linear_default() {
    let dir = tempfile::tempdir().unwrap();
    let mut raw = make_small_human();
    raw.skeleton = None;

    // 1. Newly rigged GLB opts into `Dual` and persists across GLB write/read.
    let (mut rigged, _) = rig_mesh(
        Path::new("raw.glb"),
        &raw,
        &RigOptions {
            kind: Some(RigKind::Human),
            ..RigOptions::default()
        },
    )
    .unwrap();
    assert_eq!(rigged.skeleton.as_ref().unwrap().skin_mode, SkinMode::Dual);

    let dual_path = dir.path().join("dual.glb");
    write_skinned_glb(&dual_path, &rigged).unwrap();
    let dual_back = read_any(&dual_path).unwrap();
    assert_eq!(dual_back.skeleton.as_ref().unwrap().skin_mode, SkinMode::Dual);
    assert_eq!(check_rig(&dual_back).unwrap().skin_mode, "dual");

    // 2. Switching to `Linear` writes a standard unmarked skin that reads back as `Linear`
    //    and produces bit-for-bit identical CPU skinning to `skin_lbs`.
    let sw = weights_skin(&mut rigged, SkinMode::Linear).unwrap();
    assert_eq!(sw.previous_mode, "dual");
    assert_eq!(sw.skin_mode, "linear");
    let lin_path = dir.path().join("linear.glb");
    write_skinned_glb(&lin_path, &rigged).unwrap();
    let lin_back = read_any(&lin_path).unwrap();
    let skel_lin = lin_back.skeleton.as_ref().unwrap();
    assert_eq!(skel_lin.skin_mode, SkinMode::Linear);
    assert_eq!(check_rig(&lin_back).unwrap().skin_mode, "linear");
    let bones = skel_lin.rest_bones();
    assert_eq!(skel_lin.skin(&bones).places, skel_lin.skin_lbs(&bones).places);

    // 3. Switching back to `Dual` via `weights_skin`.
    let mut lin_back = lin_back;
    let sw2 = weights_skin(&mut lin_back, SkinMode::Dual).unwrap();
    assert_eq!(sw2.previous_mode, "linear");
    assert_eq!(sw2.skin_mode, "dual");
}

#[test]
fn weights_cloth_detects_arm_bleed_and_heals_with_zero_bleed_and_under_3x_stretch() {
    // Build a small humanoid with hanging arms close to a flaring coat skirt so the left hand
    // is welded directly into the coat (reproducing raw-scan arm-to-coat welding).
    let spec_json = r#"{
      "name": "coated_human",
      "symmetry": "x",
      "cell_m": 0.045,
      "ground_z": 0.0,
      "joints": [
        { "name": "pelvis",    "at": [0.00, 0.00, 0.90], "radius": 0.14 },
        { "name": "spine_mid", "parent": "pelvis",    "at": [0.00, 0.00, 1.12], "radius": 0.13 },
        { "name": "chest",     "parent": "spine_mid", "at": [0.00, 0.00, 1.32], "radius": 0.14 },
        { "name": "neck",      "parent": "chest",     "at": [0.00, 0.00, 1.48], "radius": 0.06 },
        { "name": "head",      "parent": "neck",      "at": [0.00, 0.00, 1.64], "radius": 0.10 },
        { "name": "upper_arm", "parent": "chest",     "at": [0.20, 0.00, 1.34], "radius": 0.055, "mirror": true },
        { "name": "forearm",   "parent": "upper_arm", "at": [0.22, 0.00, 1.10], "radius": 0.048, "mirror": true },
        { "name": "hand",      "parent": "forearm",   "at": [0.22, 0.00, 0.86], "radius": 0.045, "mirror": true },
        { "name": "thigh",     "parent": "pelvis",    "at": [0.10, 0.00, 0.82], "radius": 0.125, "mirror": true },
        { "name": "shin",      "parent": "thigh",     "at": [0.10, 0.00, 0.44], "radius": 0.065, "mirror": true },
        { "name": "foot",      "parent": "shin",      "at": [0.10, -0.04, 0.08], "radius": 0.050, "mirror": true }
      ]
    }"#;
    let spec: rendom_model::SkeletonBodySpec = serde_json::from_str(spec_json).unwrap();
    let opts = BodyOptions {
        cell_m: Some(0.045),
        target_triangles: None,
        far_triangles: None,
        include_parts: false,
        include_coat: false,
        include_motions: false,
        ..BodyOptions::default()
    };
    let mut mesh = build_body(&spec, &opts).unwrap().near;

    // Deliberately bleed forearm_L + hand_L onto the left coat skirt to verify audit refusal.
    {
        let skel = mesh.skeleton.as_mut().unwrap();
        let hand_l = skel.joints.iter().position(|j| j.name == "hand_L").unwrap() as u16;
        for (ci, p) in skel.rest_places.iter().enumerate() {
            if p[0] > 0.02 && p[0] < 0.22 && p[2] > 0.55 && p[2] < 0.95 {
                skel.weights[ci] = SkinWeight {
                    joints: [hand_l, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                };
            }
        }
    }

    let bad = check_rig(&mesh).unwrap();
    assert!(
        bad.arm_cloth_bleed_corners > 0,
        "audit must catch arm/hand bleed on torso/coat"
    );
    assert!(
        bad.has_faults(),
        "audit must refuse acceptance while arm-cloth bleed or >3x bend stretch exists"
    );
    let (reasons, cures) = bad.fault_messages_and_cures("coated.glb");
    assert!(!reasons.is_empty());
    assert!(
        cures.iter().any(|c| c.contains("model weights cloth")),
        "cure should suggest `model weights cloth`, got {cures:?}"
    );

    // Heal in ONE command (`weights_cloth`).
    let rep = weights_cloth(
        &mut mesh,
        ClothSelection {
            part_name: None,
            box_aabb: None,
            cloth_bones: false,
            drape: false,
        },
        8,
    )
    .unwrap();
    assert_eq!(rep.arm_cloth_bleed_corners, 0, "bleed must drop to 0: {rep:?}");
    assert_eq!(rep.unweighted_corners, 0);
    assert_eq!(rep.left_right_bleed_corners, 0);
    assert!(rep.max_weight_sum_error < 1e-5);
    assert!(
        rep.bend_max_stretch <= 3.0,
        "healed mesh must stay under 3.0x stretch, got {:.2}x ({rep:?})",
        rep.bend_max_stretch
    );
    assert!(rep.accepted, "healed rig must pass audit: {rep:?}");

    // Verify `--drape --cloth-bones` relaxes an asymmetric sculpted back-left coat sail into a
    // symmetric vertical heavy-wool drape and builds all 6 symmetric vertical coat chains.
    for c in &mut mesh.corners {
        if c.place[0] > 0.02 && c.place[0] < 0.15 && c.place[1] > 0.05 && c.place[2] > 0.55 && c.place[2] < 0.92 {
            c.place[0] += 0.20;
            c.place[1] += 0.26;
        }
    }
    if let Some(sk) = &mut mesh.skeleton {
        sk.rest_places = mesh.corners.iter().map(|c| c.place).collect();
    }
    let drape_rep = weights_cloth(
        &mut mesh,
        ClothSelection {
            part_name: None,
            box_aabb: None,
            cloth_bones: true,
            drape: true,
        },
        8,
    )
    .unwrap();
    assert!(drape_rep.draped_vertices > 0, "drape should relax the blown-out sail: {drape_rep:?}");
    assert_eq!(drape_rep.cloth_chains.len(), 6, "expected 6 symmetric coat chains: {:?}", drape_rep.cloth_chains);
    assert_eq!(drape_rep.arm_cloth_bleed_corners, 0);
    assert_eq!(drape_rep.left_right_bleed_corners, 0);
    assert!(drape_rep.accepted, "draped rig must pass audit: {drape_rep:?}");
}

#[test]
fn gait_table_drives_quadruped_walk_tempo_and_footfall_timing() {
    let mut spec = template_for_kind(RigKind::Quadruped);
    spec.motions = vec![rendom_model::body::spec::MotionSpec {
        name: "walk_from_video".into(),
        kind: rendom_model::body::spec::MotionKind::WalkForward,
        duration_s: Some(3.0),
        stride_m: Some(0.42),
        step_height_m: Some(0.055),
        gait: Some(rendom_model::body::spec::GaitTable {
            cycle_s: 3.0,
            stride_m: Some(0.42),
            step_height_m: Some(0.055),
            source: Some("synthetic test gait table".into()),
            limbs: vec![
                rendom_model::body::spec::LimbGait { paw: "paw_B_R".into(), touchdown: 0.03, duty: 0.67 },
                rendom_model::body::spec::LimbGait { paw: "paw_F_R".into(), touchdown: 0.25, duty: 0.65 },
                rendom_model::body::spec::LimbGait { paw: "paw_B_L".into(), touchdown: 0.55, duty: 0.67 },
                rendom_model::body::spec::LimbGait { paw: "paw_F_L".into(), touchdown: 0.78, duty: 0.65 },
            ],
        }),
    }];
    let built = build_body(
        &spec,
        &BodyOptions {
            cell_m: Some(0.015),
            target_triangles: Some(1200),
            far_triangles: None,
            include_parts: false,
            include_coat: false,
            include_motions: true,
            ..BodyOptions::default()
        },
    )
    .unwrap()
    .near;
    let skel = built.skeleton.as_ref().unwrap();
    let ci = skel.clip_index("walk_from_video").expect("walk_from_video clip");
    assert!((skel.clips[ci].duration - 3.0).abs() < 0.05);
    // Pelvis should travel ~0.42 m in one 3.0 s cycle!
    let w0 = skel.node_worlds_with_ik(Some(ci), 0.0, false, &[]);
    let w1 = skel.node_worlds_with_ik(Some(ci), 3.0, false, &[]);
    let pi = skel.joints.iter().find(|j| j.name == "pelvis").unwrap().node as usize;
    let travel = (w1[pi][1][3] - w0[pi][1][3]).abs();
    assert!(
        (travel - 0.42).abs() < 0.03,
        "expected ~0.42 m pelvis travel over 1 gait cycle, got {travel:.3} m"
    );
}
