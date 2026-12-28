//! Parametric skeleton templates (human, quadruped, bird, hand) and mesh-aware auto-fitting.
//!
//! All coordinates are in engine axes: +X left, -Y front, +Z up, in metres.

use crate::body::spec::{BodySpec, JointSpec, Symmetry};
use rendom_core::Error;
use rendom_core::math::{Vec3, add, dot, scale, sub};
use rendom_mesh::{BoneNode, Joint, Mesh, Skeleton};

/// Supported high-level rig archetypes for one-command rigging and canonical naming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigKind {
    Human,
    Quadruped,
    Bird,
    Hand,
}

impl RigKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "human" | "biped" | "person" => Some(Self::Human),
            "quadruped" | "animal" | "cat" | "dog" | "horse" => Some(Self::Quadruped),
            "bird" | "avian" => Some(Self::Bird),
            "hand" => Some(Self::Hand),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Quadruped => "quadruped",
            Self::Bird => "bird",
            Self::Hand => "hand",
        }
    }
}

/// Build a canonical-named humanoid [`BodySpec`] matching `rendom_mesh::retarget::CANONICAL_CHAINS`.
pub fn human_template_spec() -> BodySpec {
    let j = |name: &str, parent: Option<&str>, at: Vec3, radius: f32, mirror: bool| JointSpec {
        name: name.into(),
        parent: parent.map(str::to_owned),
        at,
        radius,
        parent_radius: None,
        aspect: None,
        smooth_m: Some(0.02),
        density: None,
        capsule: true,
        spline: false,
        mirror,
    };
    BodySpec {
        name: "human_template".into(),
        symmetry: Symmetry::X,
        cell_m: 0.012,
        ground_z: Some(0.0),
        ground_bevel_m: Some(0.004),
        joints: vec![
            j("root", None, [0.0, 0.0, 0.0], 0.01, false),
            j("pelvis", Some("root"), [0.0, 0.0, 0.92], 0.115, false),
            j("spine_mid", Some("pelvis"), [0.0, 0.005, 1.09], 0.105, false),
            j("chest", Some("spine_mid"), [0.0, 0.0, 1.29], 0.125, false),
            j("neck", Some("chest"), [0.0, 0.0, 1.44], 0.055, false),
            j("head", Some("neck"), [0.0, -0.005, 1.58], 0.095, false),
            j("clavicle", Some("chest"), [0.09, 0.005, 1.38], 0.055, true),
            j("upper_arm", Some("clavicle"), [0.185, 0.005, 1.375], 0.055, true),
            j("forearm", Some("upper_arm"), [0.38, 0.015, 1.19], 0.042, true),
            j("hand", Some("forearm"), [0.55, -0.005, 1.01], 0.032, true),
            j("thigh", Some("pelvis"), [0.095, 0.0, 0.875], 0.082, true),
            j("shin", Some("thigh"), [0.10, -0.005, 0.475], 0.058, true),
            j("foot", Some("shin"), [0.10, 0.01, 0.085], 0.042, true),
            j("toe", Some("foot"), [0.10, -0.095, 0.028], 0.032, true),
        ],
        volumes: Vec::new(),
        eyes: Vec::new(),
        whiskers: Vec::new(),
        coat: None,
        motions: Vec::new(),
    }
}

/// Build an anatomical quadruped [`BodySpec`] matching `body::motion`'s quadruped solver.
pub fn quadruped_template_spec() -> BodySpec {
    let j = |name: &str, parent: Option<&str>, at: Vec3, radius: f32, mirror: bool| JointSpec {
        name: name.into(),
        parent: parent.map(str::to_owned),
        at,
        radius,
        parent_radius: None,
        aspect: None,
        smooth_m: Some(0.015),
        density: None,
        capsule: true,
        spline: false,
        mirror,
    };
    BodySpec {
        name: "quadruped_template".into(),
        symmetry: Symmetry::X,
        cell_m: 0.006,
        ground_z: Some(0.0),
        ground_bevel_m: Some(0.003),
        joints: vec![
            j("pelvis", None, [0.0, 0.12, 0.21], 0.045, false),
            j("spine_mid", Some("pelvis"), [0.0, 0.01, 0.215], 0.044, false),
            j("chest", Some("spine_mid"), [0.0, -0.09, 0.21], 0.048, false),
            j("neck_base", Some("chest"), [0.0, -0.145, 0.235], 0.036, false),
            j("neck_mid", Some("neck_base"), [0.0, -0.175, 0.268], 0.031, false),
            j("head", Some("neck_mid"), [0.0, -0.205, 0.295], 0.040, false),
            j("muzzle", Some("head"), [0.0, -0.245, 0.280], 0.018, false),
            j("ear_base", Some("head"), [0.024, -0.198, 0.322], 0.015, true),
            j("ear_tip", Some("ear_base"), [0.044, -0.200, 0.355], 0.006, true),
            j("tail_1", Some("pelvis"), [0.0, 0.170, 0.220], 0.020, false),
            j("tail_2", Some("tail_1"), [0.0, 0.220, 0.225], 0.018, false),
            j("tail_3", Some("tail_2"), [0.0, 0.268, 0.235], 0.016, false),
            j("tail_4", Some("tail_3"), [0.0, 0.312, 0.252], 0.014, false),
            j("tail_tip", Some("tail_4"), [0.0, 0.350, 0.275], 0.010, false),
            j("scapula", Some("chest"), [0.025, -0.100, 0.238], 0.022, true),
            j("shoulder", Some("scapula"), [0.038, -0.122, 0.180], 0.024, true),
            j("elbow", Some("shoulder"), [0.038, -0.098, 0.120], 0.020, true),
            j("wrist", Some("elbow"), [0.038, -0.115, 0.045], 0.014, true),
            j("paw_F", Some("wrist"), [0.038, -0.130, 0.014], 0.016, true),
            j("hip", Some("pelvis"), [0.038, 0.122, 0.198], 0.028, true),
            j("knee", Some("hip"), [0.040, 0.084, 0.126], 0.026, true),
            j("hock", Some("knee"), [0.040, 0.134, 0.068], 0.015, true),
            j("paw_B", Some("hock"), [0.042, 0.114, 0.014], 0.016, true),
        ],
        volumes: Vec::new(),
        eyes: Vec::new(),
        whiskers: Vec::new(),
        coat: None,
        motions: Vec::new(),
    }
}

/// Build an anatomical bird [`BodySpec`].
pub fn bird_template_spec() -> BodySpec {
    let j = |name: &str, parent: Option<&str>, at: Vec3, radius: f32, mirror: bool| JointSpec {
        name: name.into(),
        parent: parent.map(str::to_owned),
        at,
        radius,
        parent_radius: None,
        aspect: None,
        smooth_m: Some(0.012),
        density: None,
        capsule: true,
        spline: false,
        mirror,
    };
    BodySpec {
        name: "bird_template".into(),
        symmetry: Symmetry::X,
        cell_m: 0.005,
        ground_z: Some(0.0),
        ground_bevel_m: Some(0.002),
        joints: vec![
            j("pelvis", None, [0.0, 0.03, 0.16], 0.038, false),
            j("spine_mid", Some("pelvis"), [0.0, -0.01, 0.185], 0.042, false),
            j("chest", Some("spine_mid"), [0.0, -0.055, 0.215], 0.044, false),
            j("neck", Some("chest"), [0.0, -0.085, 0.265], 0.022, false),
            j("head", Some("neck"), [0.0, -0.105, 0.305], 0.028, false),
            j("beak", Some("head"), [0.0, -0.155, 0.300], 0.010, false),
            j("tail_1", Some("pelvis"), [0.0, 0.095, 0.150], 0.022, false),
            j("tail_2", Some("tail_1"), [0.0, 0.165, 0.140], 0.018, false),
            j("tail_tip", Some("tail_2"), [0.0, 0.235, 0.130], 0.014, false),
            j("wing_shoulder", Some("chest"), [0.042, -0.040, 0.215], 0.020, true),
            j("wing_elbow", Some("wing_shoulder"), [0.115, -0.015, 0.215], 0.016, true),
            j("wing_wrist", Some("wing_elbow"), [0.195, -0.030, 0.218], 0.012, true),
            j("wing_tip", Some("wing_wrist"), [0.280, 0.005, 0.212], 0.008, true),
            j("thigh", Some("pelvis"), [0.024, 0.010, 0.135], 0.016, true),
            j("shin", Some("thigh"), [0.026, 0.025, 0.075], 0.010, true),
            j("foot", Some("shin"), [0.026, 0.005, 0.012], 0.010, true),
            j("toe", Some("foot"), [0.026, -0.035, 0.008], 0.008, true),
        ],
        volumes: Vec::new(),
        eyes: Vec::new(),
        whiskers: Vec::new(),
        coat: None,
        motions: Vec::new(),
    }
}

/// Build a 5-finger articulated hand [`BodySpec`] (`symmetry: None`).
pub fn hand_template_spec() -> BodySpec {
    let j = |name: &str, parent: Option<&str>, at: Vec3, radius: f32| JointSpec {
        name: name.into(),
        parent: parent.map(str::to_owned),
        at,
        radius,
        parent_radius: None,
        aspect: None,
        smooth_m: Some(0.006),
        density: None,
        capsule: true,
        spline: false,
        mirror: false,
    };
    BodySpec {
        name: "hand_template".into(),
        symmetry: Symmetry::None,
        cell_m: 0.0025,
        ground_z: None,
        ground_bevel_m: None,
        joints: vec![
            j("wrist", None, [0.0, 0.0, 0.0], 0.024),
            j("palm", Some("wrist"), [0.0, -0.048, 0.0], 0.022),
            // Thumb (+X side)
            j("thumb_01", Some("wrist"), [0.026, -0.026, -0.004], 0.013),
            j("thumb_02", Some("thumb_01"), [0.052, -0.054, -0.006], 0.011),
            j("thumb_03", Some("thumb_02"), [0.070, -0.078, -0.007], 0.009),
            // Index
            j("index_01", Some("palm"), [0.026, -0.092, 0.0], 0.0105),
            j("index_02", Some("index_01"), [0.028, -0.128, 0.0], 0.0092),
            j("index_03", Some("index_02"), [0.029, -0.156, 0.0], 0.0078),
            j("index_tip", Some("index_03"), [0.030, -0.178, 0.0], 0.0065),
            // Middle
            j("middle_01", Some("palm"), [0.007, -0.096, 0.002], 0.0108),
            j("middle_02", Some("middle_01"), [0.007, -0.136, 0.002], 0.0095),
            j("middle_03", Some("middle_02"), [0.007, -0.168, 0.002], 0.0080),
            j("middle_tip", Some("middle_03"), [0.007, -0.192, 0.002], 0.0066),
            // Ring
            j("ring_01", Some("palm"), [-0.012, -0.092, 0.001], 0.0102),
            j("ring_02", Some("ring_01"), [-0.013, -0.128, 0.001], 0.0088),
            j("ring_03", Some("ring_02"), [-0.014, -0.156, 0.001], 0.0074),
            j("ring_tip", Some("ring_03"), [-0.015, -0.178, 0.001], 0.0062),
            // Pinky
            j("pinky_01", Some("palm"), [-0.030, -0.084, -0.002], 0.0088),
            j("pinky_02", Some("pinky_01"), [-0.032, -0.112, -0.002], 0.0076),
            j("pinky_03", Some("pinky_02"), [-0.034, -0.134, -0.002], 0.0065),
            j("pinky_tip", Some("pinky_03"), [-0.035, -0.152, -0.002], 0.0055),
        ],
        volumes: Vec::new(),
        eyes: Vec::new(),
        whiskers: Vec::new(),
        coat: None,
        motions: Vec::new(),
    }
}

pub fn template_for_kind(kind: RigKind) -> BodySpec {
    match kind {
        RigKind::Human => human_template_spec(),
        RigKind::Quadruped => quadruped_template_spec(),
        RigKind::Bird => bird_template_spec(),
        RigKind::Hand => hand_template_spec(),
    }
}

/// Convert a [`BodySpec`] into a rest-pose [`Skeleton`] (without weights yet).
pub fn skeleton_from_body_spec(spec: &BodySpec) -> Result<Skeleton, Error> {
    let resolved = spec.resolve()?;
    let mut nodes = Vec::with_capacity(resolved.joints.len());
    let mut joints = Vec::with_capacity(resolved.joints.len());
    for (i, j) in resolved.joints.iter().enumerate() {
        let translation = match j.parent {
            Some(p) => sub(j.at, resolved.joints[p].at),
            None => j.at,
        };
        nodes.push(BoneNode {
            name: j.name.clone(),
            parent: j.parent.map(|p| p as u32),
            translation,
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        });
        joints.push(Joint {
            name: j.name.clone(),
            node: i as u32,
            inverse_bind: [
                [1.0, 0.0, 0.0, -j.at[0]],
                [0.0, 1.0, 0.0, -j.at[1]],
                [0.0, 0.0, 1.0, -j.at[2]],
            ],
        });
    }
    Ok(Skeleton {
        nodes,
        joints,
        rest_places: Vec::new(),
        rest_normals: Vec::new(),
        weights: Vec::new(),
        clips: Vec::new(),
        skin_mode: rendom_mesh::SkinMode::Dual,
    })
}

/// Fit a template [`BodySpec`] to `mesh`'s exact anatomy using cross-section centroid tracing
/// (legs, torso, arms, head/ears) and centerline marching (arbitrary horizontal or upright tails),
/// falling back to bounded proportional fitting + safe interior projection for custom specs.
pub fn auto_fit_body_spec(spec: &BodySpec, mesh: &Mesh) -> Result<Skeleton, Error> {
    let resolved = spec.resolve()?;
    let mut positions: Vec<Vec3> = resolved.joints.iter().map(|j| j.at).collect();
    if positions.is_empty() {
        return skeleton_from_body_spec(spec);
    }

    // Try dedicated anatomical slice/centerline fitting for our standard templates first.
    let did_anatomical = if spec.name == "quadruped_template" {
        fit_quadruped_anatomical(&mut positions, &resolved.joints, mesh)
    } else if spec.name == "human_template" {
        fit_human_anatomical(&mut positions, &resolved.joints, mesh)
    } else {
        false
    };

    if !did_anatomical {
        // Compute template joint bounds (ignoring origin-anchored `root` if other joints are elevated).
        let mut t_lo = [f32::INFINITY; 3];
        let mut t_hi = [f32::NEG_INFINITY; 3];
        for (i, &p) in positions.iter().enumerate() {
            if resolved.joints[i].name == "root" && resolved.joints.len() > 2 && p == [0.0, 0.0, 0.0] {
                continue;
            }
            for k in 0..3 {
                t_lo[k] = t_lo[k].min(p[k]);
                t_hi[k] = t_hi[k].max(p[k]);
            }
        }
        if let Some(gz) = resolved.ground_z {
            t_lo[2] = t_lo[2].min(gz);
        }
        let t_span = [
            (t_hi[0] - t_lo[0]).max(1e-4),
            (t_hi[1] - t_lo[1]).max(1e-4),
            (t_hi[2] - t_lo[2]).max(1e-4),
        ];
        let t_mid = [
            0.5 * (t_lo[0] + t_hi[0]),
            0.5 * (t_lo[1] + t_hi[1]),
            t_lo[2],
        ];

        let m_lo = mesh.bounds[0];
        let m_hi = mesh.bounds[1];
        let m_span = [
            (m_hi[0] - m_lo[0]).max(1e-4),
            (m_hi[1] - m_lo[1]).max(1e-4),
            (m_hi[2] - m_lo[2]).max(1e-4),
        ];
        let m_mid = [
            0.5 * (m_lo[0] + m_hi[0]),
            0.5 * (m_lo[1] + m_hi[1]),
            m_lo[2],
        ];

        let s_z = (m_span[2] * 0.94) / t_span[2];
        let s_x = ((m_span[0] * 0.88) / t_span[0]).clamp(s_z * 0.55, s_z * 1.65);
        let s_y = ((m_span[1] * 0.90) / t_span[1]).clamp(s_z * 0.55, s_z * 1.65);

        for (i, p) in positions.iter_mut().enumerate() {
            if resolved.joints[i].name == "root" && resolved.joints.len() > 2 && *p == [0.0, 0.0, 0.0] {
                *p = [m_mid[0], m_mid[1], m_lo[2]];
                continue;
            }
            p[0] = m_mid[0] + (p[0] - t_mid[0]) * s_x;
            p[1] = m_mid[1] + (p[1] - t_mid[1]) * s_y;
            p[2] = m_mid[2] + (p[2] - t_mid[2]) * s_z;
        }
        pull_joints_inside_mesh(&mut positions, &resolved.joints, mesh);
    }

    // Rebuild clean rest-pose Skeleton from fitted joint positions.
    let mut nodes = Vec::with_capacity(resolved.joints.len());
    let mut joints = Vec::with_capacity(resolved.joints.len());
    for (i, j) in resolved.joints.iter().enumerate() {
        let pos = positions[i];
        let translation = match j.parent {
            Some(p) => sub(pos, positions[p]),
            None => pos,
        };
        nodes.push(BoneNode {
            name: j.name.clone(),
            parent: j.parent.map(|p| p as u32),
            translation,
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        });
        joints.push(Joint {
            name: j.name.clone(),
            node: i as u32,
            inverse_bind: [
                [1.0, 0.0, 0.0, -pos[0]],
                [0.0, 1.0, 0.0, -pos[1]],
                [0.0, 0.0, 1.0, -pos[2]],
            ],
        });
    }
    Ok(Skeleton {
        nodes,
        joints,
        rest_places: Vec::new(),
        rest_normals: Vec::new(),
        weights: Vec::new(),
        clips: Vec::new(),
        skin_mode: rendom_mesh::SkinMode::Dual,
    })
}

fn centroid_of(pts: &[Vec3]) -> Option<Vec3> {
    if pts.is_empty() {
        return None;
    }
    let mut s = [0.0f32; 3];
    for &p in pts {
        s = add(s, p);
    }
    Some(scale(s, 1.0 / pts.len() as f32))
}

fn sample_mesh_points(mesh: &Mesh, max_pts: usize) -> Vec<Vec3> {
    let step = (mesh.corners.len() / max_pts.max(1)).max(1);
    mesh.corners.iter().step_by(step).map(|c| c.place).collect()
}

/// Anatomical quadruped fitter: traces 4 leg columns by horizontal cross-section centroids,
/// finds torso spine, head/muzzle/ears, and marches along ANY tail pose (horizontal or upright!).
fn fit_quadruped_anatomical(
    positions: &mut [Vec3],
    joints: &[crate::body::spec::ResolvedJoint],
    mesh: &Mesh,
) -> bool {
    let pts = sample_mesh_points(mesh, 10_000);
    if pts.len() < 40 {
        return false;
    }
    let lo = mesh.bounds[0];
    let hi = mesh.bounds[1];
    let span = [
        (hi[0] - lo[0]).max(1e-4),
        (hi[1] - lo[1]).max(1e-4),
        (hi[2] - lo[2]).max(1e-4),
    ];
    let mid_x = 0.5 * (lo[0] + hi[0]);

    // 1. Find the 4 legs from the lower 35% of the mesh height (below the belly, clear of tail & head).
    let leg_z_cap = lo[2] + span[2] * 0.36;
    let low_pts: Vec<Vec3> = pts.iter().copied().filter(|p| p[2] <= leg_z_cap).collect();
    if low_pts.len() < 16 {
        return false;
    }
    let leg_y_lo = low_pts.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let leg_y_hi = low_pts.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let leg_y_mid = 0.5 * (leg_y_lo + leg_y_hi);
    if leg_y_hi - leg_y_lo < span[1] * 0.15 {
        return false;
    }

    // Verify front direction: engine front is -Y. Check average Z of upper body on -Y vs +Y.
    let front_z_max = pts
        .iter()
        .filter(|p| p[1] < leg_y_mid)
        .map(|p| p[2])
        .fold(f32::NEG_INFINITY, f32::max);
    let back_z_max = pts
        .iter()
        .filter(|p| p[1] > leg_y_mid)
        .map(|p| p[2])
        .fold(f32::NEG_INFINITY, f32::max);
    // Estimate standing body back height from torso core between front and hind legs (excludes upright tail & head).
    let core_y_lo = leg_y_lo + (leg_y_hi - leg_y_lo) * 0.25;
    let core_y_hi = leg_y_hi - (leg_y_hi - leg_y_lo) * 0.25;
    let torso_core: Vec<Vec3> = pts
        .iter()
        .copied()
        .filter(|p| p[1] >= core_y_lo && p[1] <= core_y_hi)
        .collect();
    let torso_z_hi = torso_core
        .iter()
        .map(|p| p[2])
        .fold(lo[2] + span[2] * 0.5, f32::max);
    let torso_z_lo = torso_core
        .iter()
        .map(|p| p[2])
        .fold(hi[2], f32::min);
    let body_h = (torso_z_hi - lo[2]).max(span[2] * 0.45);
    let torso_mid_z = 0.5 * (torso_z_lo + torso_z_hi).max(lo[2] + body_h * 0.65);
    let _ = (front_z_max, back_z_max);

    // Helper: slice centroid inside one leg quadrant (front: y < leg_y_mid, left: x >= mid_x).
    let leg_slice = |is_front: bool, is_left: bool, z_frac: f32| -> Option<Vec3> {
        let z_target = lo[2] + body_h * z_frac;
        let dz = (body_h * 0.12).max(0.01);
        let slice: Vec<Vec3> = pts
            .iter()
            .copied()
            .filter(|p| {
                let y_ok = if is_front { p[1] < leg_y_mid } else { p[1] >= leg_y_mid };
                let x_ok = if is_left { p[0] >= mid_x } else { p[0] <= mid_x };
                y_ok && x_ok && (p[2] - z_target).abs() <= dz
            })
            .collect();
        centroid_of(&slice).map(|c| [c[0], c[1], z_target])
    };

    // Trace symmetrical front & hind leg columns (symmetrizing X across mid_x for clean rigs).
    let front_paw_l = leg_slice(true, true, 0.06)
        .unwrap_or([mid_x + span[0] * 0.25, leg_y_lo + 0.02, lo[2] + body_h * 0.06]);
    let front_wrist_l = leg_slice(true, true, 0.20).unwrap_or([
        front_paw_l[0],
        front_paw_l[1] + body_h * 0.04,
        lo[2] + body_h * 0.20,
    ]);
    let front_elbow_l = leg_slice(true, true, 0.48).unwrap_or([
        front_paw_l[0],
        front_paw_l[1] + body_h * 0.08,
        lo[2] + body_h * 0.48,
    ]);
    let front_sh_l = leg_slice(true, true, 0.72).unwrap_or([
        front_paw_l[0],
        front_paw_l[1] + body_h * 0.02,
        lo[2] + body_h * 0.72,
    ]);
    let front_scap_l = [
        mid_x + (front_sh_l[0] - mid_x) * 0.65,
        front_sh_l[1] + (leg_y_hi - leg_y_lo) * 0.08,
        (torso_z_hi - body_h * 0.08).max(front_sh_l[2] + body_h * 0.14),
    ];

    let hind_paw_l = leg_slice(false, true, 0.06)
        .unwrap_or([mid_x + span[0] * 0.25, leg_y_hi - 0.02, lo[2] + body_h * 0.06]);
    let hind_hock_l = leg_slice(false, true, 0.28).unwrap_or([
        hind_paw_l[0],
        hind_paw_l[1] + body_h * 0.05,
        lo[2] + body_h * 0.28,
    ]);
    let hind_knee_l = leg_slice(false, true, 0.52).unwrap_or([
        hind_paw_l[0],
        hind_paw_l[1] - body_h * 0.08,
        lo[2] + body_h * 0.52,
    ]);
    let hind_hip_l = leg_slice(false, true, 0.76).unwrap_or([
        hind_paw_l[0],
        hind_paw_l[1],
        lo[2] + body_h * 0.76,
    ]);

    // 2. Spine along torso core from pelvis (at hind hip Y) to chest (at front shoulder Y).
    let pelvis_y = hind_hip_l[1];
    let chest_y = front_sh_l[1];
    let spine_mid_y = 0.5 * (pelvis_y + chest_y);
    let torso_z_at = |y: f32| -> f32 {
        let dy = (pelvis_y - chest_y).abs().max(0.04) * 0.22;
        let sl: Vec<Vec3> = pts
            .iter()
            .copied()
            .filter(|p| (p[1] - y).abs() <= dy && p[2] > lo[2] + body_h * 0.35 && p[2] <= torso_z_hi + body_h * 0.08)
            .collect();
        centroid_of(&sl).map_or(torso_mid_z, |c| c[2])
    };
    let pelvis_p = [mid_x, pelvis_y, torso_z_at(pelvis_y)];
    let spine_mid_p = [mid_x, spine_mid_y, torso_z_at(spine_mid_y)];
    let chest_p = [mid_x, chest_y, torso_z_at(chest_y)];

    // 3. Head, neck, muzzle, ears (forward of chest_y).
    let head_pts: Vec<Vec3> = pts
        .iter()
        .copied()
        .filter(|p| p[1] < chest_y - (pelvis_y - chest_y).abs() * 0.12 && p[2] > lo[2] + body_h * 0.45)
        .collect();
    let head_p = centroid_of(&head_pts).unwrap_or([
        mid_x,
        lo[1] + span[1] * 0.14,
        (hi[2] - body_h * 0.20).max(chest_p[2] + body_h * 0.18),
    ]);
    let muzzle_y = head_pts
        .iter()
        .map(|p| p[1])
        .fold(head_p[1] - 0.03, f32::min);
    let muzzle_pts: Vec<Vec3> = head_pts
        .iter()
        .copied()
        .filter(|p| p[1] <= muzzle_y + (head_p[1] - muzzle_y).abs().max(0.01) * 0.35)
        .collect();
    let muzzle_p = centroid_of(&muzzle_pts)
        .map(|c| [mid_x, c[1] + 0.008, c[2]])
        .unwrap_or([mid_x, muzzle_y + 0.01, head_p[2] - 0.01]);
    let neck_base_p = [
        mid_x,
        chest_p[1] + (head_p[1] - chest_p[1]) * 0.35,
        chest_p[2] + (head_p[2] - chest_p[2]) * 0.30,
    ];
    let neck_mid_p = [
        mid_x,
        chest_p[1] + (head_p[1] - chest_p[1]) * 0.68,
        chest_p[2] + (head_p[2] - chest_p[2]) * 0.68,
    ];

    // Ears: highest lateral points in head cluster (above head_p[2]).
    let ear_cand: Vec<Vec3> = head_pts
        .iter()
        .copied()
        .filter(|p| p[0] > mid_x + span[0] * 0.06 && p[2] > head_p[2] + body_h * 0.05)
        .collect();
    let ear_tip_l = ear_cand
        .iter()
        .copied()
        .max_by(|a, b| a[2].total_cmp(&b[2]))
        .map(|p| [p[0], p[1], p[2] - 0.004])
        .unwrap_or([mid_x + span[0] * 0.18, head_p[1], head_p[2] + body_h * 0.12]);
    let ear_base_l = [
        mid_x + (ear_tip_l[0] - mid_x) * 0.58,
        0.5 * (head_p[1] + ear_tip_l[1]),
        head_p[2] + (ear_tip_l[2] - head_p[2]) * 0.45,
    ];

    // 4. Tail centerline marching: handles horizontal S-tail, upright tail, OR tailless quad!
    let rump_back_y = pelvis_y + (pelvis_y - chest_y).abs().max(0.05) * 0.22;
    let tail_pts: Vec<Vec3> = pts
        .iter()
        .copied()
        .filter(|p| {
            p[1] > rump_back_y
                || (p[1] > spine_mid_y && p[2] > torso_z_hi + body_h * 0.08)
        })
        .collect();
    let tail_base = [mid_x, rump_back_y.min(hi[1] - 0.005), pelvis_p[2]];
    let mut tail_chain = [tail_base; 5];
    if tail_pts.len() >= 10 {
        // Order tail points by distance from `tail_base`, split into 5 bins, take each bin's centroid!
        let mut with_d: Vec<(f32, Vec3)> = tail_pts
            .iter()
            .map(|&p| {
                let d = sub(p, tail_base);
                (dot(d, d).sqrt(), p)
            })
            .collect();
        with_d.sort_by(|a, b| a.0.total_cmp(&b.0));
        let max_d = with_d.last().map_or(0.0, |x| x.0);
        if max_d > body_h * 0.12 {
            for seg in 0..5 {
                let lo_idx = seg * with_d.len() / 5;
                let hi_idx = ((seg + 1) * with_d.len() / 5).max(lo_idx + 1).min(with_d.len());
                let slice: Vec<Vec3> = with_d[lo_idx..hi_idx].iter().map(|x| x.1).collect();
                if let Some(c) = centroid_of(&slice) {
                    tail_chain[seg] = [mid_x, c[1], c[2]];
                }
            }
        } else {
            // Short nub or no tail: place softly inside rump.
            for seg in 0..5 {
                let f = (seg as f32 + 1.0) * 0.004;
                tail_chain[seg] = [mid_x, (pelvis_p[1] + f).min(hi[1] - 0.005), pelvis_p[2]];
            }
        }
    } else {
        for seg in 0..5 {
            let f = (seg as f32 + 1.0) * 0.004;
            tail_chain[seg] = [mid_x, (pelvis_p[1] + f).min(hi[1] - 0.005), pelvis_p[2]];
        }
    }

    let mirror = |p: Vec3| -> Vec3 { [2.0 * mid_x - p[0], p[1], p[2]] };

    // Assign all fitted joint positions by name.
    for (i, j) in joints.iter().enumerate() {
        positions[i] = match j.name.as_str() {
            "pelvis" => pelvis_p,
            "spine_mid" => spine_mid_p,
            "chest" => chest_p,
            "neck_base" => neck_base_p,
            "neck_mid" => neck_mid_p,
            "head" => head_p,
            "muzzle" => muzzle_p,
            "ear_base_L" => ear_base_l,
            "ear_base_R" => mirror(ear_base_l),
            "ear_tip_L" => ear_tip_l,
            "ear_tip_R" => mirror(ear_tip_l),
            "tail_1" => tail_chain[0],
            "tail_2" => tail_chain[1],
            "tail_3" => tail_chain[2],
            "tail_4" => tail_chain[3],
            "tail_tip" => tail_chain[4],
            "scapula_L" => front_scap_l,
            "scapula_R" => mirror(front_scap_l),
            "shoulder_L" => front_sh_l,
            "shoulder_R" => mirror(front_sh_l),
            "elbow_L" => front_elbow_l,
            "elbow_R" => mirror(front_elbow_l),
            "wrist_L" => front_wrist_l,
            "wrist_R" => mirror(front_wrist_l),
            "paw_F_L" => front_paw_l,
            "paw_F_R" => mirror(front_paw_l),
            "hip_L" => hind_hip_l,
            "hip_R" => mirror(hind_hip_l),
            "knee_L" => hind_knee_l,
            "knee_R" => mirror(hind_knee_l),
            "hock_L" => hind_hock_l,
            "hock_R" => mirror(hind_hock_l),
            "paw_B_L" => hind_paw_l,
            "paw_B_R" => mirror(hind_paw_l),
            _ => positions[i],
        };
    }
    true
}

/// Anatomical humanoid fitter: traces left/right legs, center spine/head, and T/A-pose arm columns.
fn fit_human_anatomical(
    positions: &mut [Vec3],
    joints: &[crate::body::spec::ResolvedJoint],
    mesh: &Mesh,
) -> bool {
    let pts = sample_mesh_points(mesh, 10_000);
    if pts.len() < 40 {
        return false;
    }
    let lo = mesh.bounds[0];
    let hi = mesh.bounds[1];
    let span = [
        (hi[0] - lo[0]).max(1e-4),
        (hi[1] - lo[1]).max(1e-4),
        (hi[2] - lo[2]).max(1e-4),
    ];
    let h = span[2];
    let mid_x = 0.5 * (lo[0] + hi[0]);
    let mid_y = 0.5 * (lo[1] + hi[1]);

    // Helper: slice centroid at height fraction `f` in X range `[x0, x1]`.
    let slice_x = |f: f32, x0: f32, x1: f32| -> Option<Vec3> {
        let z = lo[2] + h * f;
        let dz = h * 0.045;
        let sl: Vec<Vec3> = pts
            .iter()
            .copied()
            .filter(|p| (p[2] - z).abs() <= dz && p[0] >= x0 && p[0] <= x1)
            .collect();
        centroid_of(&sl).map(|c| [c[0], c[1], z])
    };

    let torso_w = (span[0] * 0.24).min(h * 0.14);
    let pelvis_p = slice_x(0.52, mid_x - torso_w, mid_x + torso_w)
        .map(|c| [mid_x, c[1], c[2]])
        .unwrap_or([mid_x, mid_y, lo[2] + h * 0.52]);
    let spine_mid_p = slice_x(0.62, mid_x - torso_w, mid_x + torso_w)
        .map(|c| [mid_x, c[1], c[2]])
        .unwrap_or([mid_x, mid_y, lo[2] + h * 0.62]);
    let chest_p = slice_x(0.74, mid_x - torso_w, mid_x + torso_w)
        .map(|c| [mid_x, c[1], c[2]])
        .unwrap_or([mid_x, mid_y, lo[2] + h * 0.74]);
    let neck_p = slice_x(0.84, mid_x - torso_w * 0.6, mid_x + torso_w * 0.6)
        .map(|c| [mid_x, c[1], c[2]])
        .unwrap_or([mid_x, mid_y, lo[2] + h * 0.84]);
    let head_p = slice_x(0.92, mid_x - torso_w * 0.7, mid_x + torso_w * 0.7)
        .map(|c| [mid_x, c[1], c[2]])
        .unwrap_or([mid_x, mid_y, lo[2] + h * 0.92]);

    // Left leg (+X) slices; right leg mirrors across mid_x.
    let thigh_l = slice_x(0.48, mid_x + 0.005, hi[0])
        .unwrap_or([mid_x + h * 0.055, pelvis_p[1], lo[2] + h * 0.48]);
    let shin_l = slice_x(0.27, mid_x + 0.005, hi[0])
        .unwrap_or([thigh_l[0], thigh_l[1], lo[2] + h * 0.27]);
    let foot_l = slice_x(0.05, mid_x + 0.005, hi[0])
        .unwrap_or([shin_l[0], shin_l[1], lo[2] + h * 0.05]);
    let toe_y = pts
        .iter()
        .filter(|p| p[0] > mid_x && p[2] < lo[2] + h * 0.10)
        .map(|p| p[1])
        .fold(foot_l[1] - h * 0.04, f32::min);
    let toe_l = [foot_l[0], toe_y + h * 0.012, lo[2] + h * 0.02];

    // Left arm (+X): find farthest lateral vertex in upper body (handles T-pose, A-pose, or arms down!).
    let arm_pts: Vec<Vec3> = pts
        .iter()
        .copied()
        .filter(|p| p[0] > mid_x + torso_w * 0.75 && p[2] > lo[2] + h * 0.35 && p[2] < lo[2] + h * 0.86)
        .collect();
    let hand_l = arm_pts
        .iter()
        .copied()
        .max_by(|a, b| a[0].total_cmp(&b[0]))
        .map(|p| [p[0] - h * 0.02, p[1], p[2]])
        .unwrap_or([mid_x + span[0] * 0.42, chest_p[1], lo[2] + h * 0.58]);
    let upper_arm_l = [
        (mid_x + torso_w * 0.72).min(hand_l[0]),
        chest_p[1],
        lo[2] + h * 0.79,
    ];
    let clavicle_l = [
        mid_x + (upper_arm_l[0] - mid_x) * 0.48,
        chest_p[1],
        lo[2] + h * 0.80,
    ];
    let forearm_l = [
        0.5 * (upper_arm_l[0] + hand_l[0]),
        0.5 * (upper_arm_l[1] + hand_l[1]),
        0.5 * (upper_arm_l[2] + hand_l[2]),
    ];

    let mirror = |p: Vec3| -> Vec3 { [2.0 * mid_x - p[0], p[1], p[2]] };
    let root_p = [mid_x, pelvis_p[1], lo[2]];

    for (i, j) in joints.iter().enumerate() {
        positions[i] = match j.name.as_str() {
            "root" => root_p,
            "pelvis" => pelvis_p,
            "spine_mid" => spine_mid_p,
            "chest" => chest_p,
            "neck" => neck_p,
            "head" => head_p,
            "clavicle_L" => clavicle_l,
            "clavicle_R" => mirror(clavicle_l),
            "upper_arm_L" => upper_arm_l,
            "upper_arm_R" => mirror(upper_arm_l),
            "forearm_L" => forearm_l,
            "forearm_R" => mirror(forearm_l),
            "hand_L" => hand_l,
            "hand_R" => mirror(hand_l),
            "thigh_L" => thigh_l,
            "thigh_R" => mirror(thigh_l),
            "shin_L" => shin_l,
            "shin_R" => mirror(shin_l),
            "foot_L" => foot_l,
            "foot_R" => mirror(foot_l),
            "toe_L" => toe_l,
            "toe_R" => mirror(toe_l),
            _ => positions[i],
        };
    }
    true
}

/// Fit an existing foreign [`Skeleton`]'s world joint positions to `mesh`'s bounds & interior.
pub fn auto_fit_skeleton(skel: &Skeleton, mesh: &Mesh) -> Skeleton {
    let worlds = super::joints::rest_world_matrices(skel);
    let mut jpos: Vec<Vec3> = skel
        .joints
        .iter()
        .map(|j| {
            let w = &worlds[j.node as usize];
            [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32]
        })
        .collect();
    if jpos.is_empty() {
        return skel.clone();
    }
    let mut s_lo = [f32::INFINITY; 3];
    let mut s_hi = [f32::NEG_INFINITY; 3];
    for &p in &jpos {
        for k in 0..3 {
            s_lo[k] = s_lo[k].min(p[k]);
            s_hi[k] = s_hi[k].max(p[k]);
        }
    }
    let s_span = [
        (s_hi[0] - s_lo[0]).max(1e-4),
        (s_hi[1] - s_lo[1]).max(1e-4),
        (s_hi[2] - s_lo[2]).max(1e-4),
    ];
    let m_lo = mesh.bounds[0];
    let m_hi = mesh.bounds[1];
    let m_span = [
        (m_hi[0] - m_lo[0]).max(1e-4),
        (m_hi[1] - m_lo[1]).max(1e-4),
        (m_hi[2] - m_lo[2]).max(1e-4),
    ];
    let scale_uni = (m_span[2] * 0.94) / s_span[2];
    let s_mid = [0.5 * (s_lo[0] + s_hi[0]), 0.5 * (s_lo[1] + s_hi[1]), s_lo[2]];
    let m_mid = [0.5 * (m_lo[0] + m_hi[0]), 0.5 * (m_lo[1] + m_hi[1]), m_lo[2]];
    for p in &mut jpos {
        p[0] = m_mid[0] + (p[0] - s_mid[0]) * scale_uni;
        p[1] = m_mid[1] + (p[1] - s_mid[1]) * scale_uni;
        p[2] = m_mid[2] + (p[2] - s_mid[2]) * scale_uni;
    }

    let mut out = skel.clone();
    // Rebuild clean identity-rotation nodes at fitted positions so local axes stay unscaled.
    let mut node_pos: Vec<Vec3> = worlds
        .iter()
        .map(|w| [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32])
        .collect();
    for (ji, j) in out.joints.iter().enumerate() {
        node_pos[j.node as usize] = jpos[ji];
    }
    // Pull any outside joint node inside mesh bbox/surface.
    let max_span = m_span[0].max(m_span[1]).max(m_span[2]);
    let pad = max_span * 0.02;
    for (ji, j) in out.joints.iter().enumerate() {
        let p = &mut node_pos[j.node as usize];
        let mut outside = false;
        for k in 0..3 {
            if p[k] < m_lo[k] - pad || p[k] > m_hi[k] + pad {
                outside = true;
            }
        }
        if outside {
            *p = pull_point_inside(*p, mesh, max_span);
            jpos[ji] = *p;
        }
    }
    for (i, n) in out.nodes.iter_mut().enumerate() {
        let pos = node_pos[i];
        n.translation = match n.parent {
            Some(p) => sub(pos, node_pos[p as usize]),
            None => pos,
        };
        n.rotation = [0.0, 0.0, 0.0, 1.0];
        n.scale = [1.0, 1.0, 1.0];
        n.matrix = None;
    }
    for j in &mut out.joints {
        let pos = node_pos[j.node as usize];
        j.inverse_bind = [
            [1.0, 0.0, 0.0, -pos[0]],
            [0.0, 1.0, 0.0, -pos[1]],
            [0.0, 0.0, 1.0, -pos[2]],
        ];
    }
    out
}

fn pull_joints_inside_mesh(
    positions: &mut [Vec3],
    joints: &[crate::body::spec::ResolvedJoint],
    mesh: &Mesh,
) {
    if mesh.corners.is_empty() {
        return;
    }
    let span = mesh.size();
    let max_span = span[0].max(span[1]).max(span[2]).max(1e-4);
    let m_lo = mesh.bounds[0];
    let m_hi = mesh.bounds[1];

    for (i, p) in positions.iter_mut().enumerate() {
        if joints[i].name == "root" {
            continue;
        }
        let in_box = p[0] >= m_lo[0]
            && p[0] <= m_hi[0]
            && p[1] >= m_lo[1]
            && p[1] <= m_hi[1]
            && p[2] >= m_lo[2]
            && p[2] <= m_hi[2];
        // Check nearest corner normal to see if joint sits outside the surface.
        let (nearest_p, nearest_n, dist2) = nearest_corner(*p, mesh);
        let to_joint = sub(*p, nearest_p);
        let outside_surf = dot(to_joint, nearest_n) > 0.0 && dist2 > (max_span * 0.015).powi(2);
        if !in_box || outside_surf {
            let pulled = pull_point_inside(*p, mesh, max_span);
            // Keep midline joints on X=0 (or mesh X midpoint).
            let mid_x = 0.5 * (m_lo[0] + m_hi[0]);
            if joints[i].side == 0 {
                *p = [mid_x, pulled[1], pulled[2]];
            } else {
                *p = pulled;
            }
        }
    }
}

fn nearest_corner(p: Vec3, mesh: &Mesh) -> (Vec3, Vec3, f32) {
    let step = (mesh.corners.len() / 6000).max(1);
    let mut best_d2 = f32::INFINITY;
    let mut best_p = mesh.corners[0].place;
    let mut best_n = mesh.corners[0].normal;
    for c in mesh.corners.iter().step_by(step) {
        let d = sub(p, c.place);
        let d2 = dot(d, d);
        if d2 < best_d2 {
            best_d2 = d2;
            best_p = c.place;
            best_n = c.normal;
        }
    }
    (best_p, best_n, best_d2)
}

fn pull_point_inside(p: Vec3, mesh: &Mesh, max_span: f32) -> Vec3 {
    let (np, nn, _) = nearest_corner(p, mesh);
    // Compute centroid of mesh vertices within a local neighbourhood around `np` to estimate limb/body center.
    let rad2 = (max_span * 0.08).powi(2);
    let step = (mesh.corners.len() / 6000).max(1);
    let mut sum = [0.0f32; 3];
    let mut cnt = 0usize;
    for c in mesh.corners.iter().step_by(step) {
        let d = sub(c.place, np);
        if dot(d, d) <= rad2 {
            sum = add(sum, c.place);
            cnt += 1;
        }
    }
    let inset = max_span * 0.025;
    let candidate = if cnt >= 6 {
        let centroid = scale(sum, 1.0 / cnt as f32);
        // Move halfway from nearest surface toward local interior centroid.
        let inward = sub(centroid, np);
        if dot(inward, nn) < 0.0 {
            add(np, scale(inward, 0.75))
        } else {
            sub(np, scale(nn, inset))
        }
    } else {
        sub(np, scale(nn, inset))
    };
    // Clamp strictly inside mesh AABB.
    [
        candidate[0].clamp(mesh.bounds[0][0], mesh.bounds[1][0]),
        candidate[1].clamp(mesh.bounds[0][1], mesh.bounds[1][1]),
        candidate[2].clamp(mesh.bounds[0][2], mesh.bounds[1][2]),
    ]
}
