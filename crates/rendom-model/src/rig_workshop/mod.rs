//! Rigging workshop: bind any mesh with geodesic weights, inspect and edit joints/weights without
//! tearing the rest pose, render universal bend sheets, and finish any rig in one command.

pub mod bend;
pub mod bind;
pub mod cloth_fix;
pub mod joints;
pub mod templates;
pub mod weights;

pub use bend::{BendAudit, BendPreset, BendReport, PoseOverride, audit_bend_poses, render_bend_sheet};
pub use bind::bind_skeleton_geodesic;
pub use cloth_fix::{ClothSelection, WeightsClothReport, weights_cloth};
pub use joints::{
    JointDeleteReport, JointInfo, JointMirrorReport, JointMoveReport, JointRenameReport,
    JointsShowReport, joints_delete, joints_mirror, joints_move, joints_rename, joints_show,
};
pub use templates::{
    RigKind, auto_fit_body_spec, auto_fit_skeleton, skeleton_from_body_spec, template_for_kind,
};
pub use weights::{
    AssignSelection, OutsideJoint, RigCheck, SmoothRegion, WeightsEditReport, WeightsSkinReport,
    WeightsTransferReport, check_rig, render_weights_heatmap, weights_assign, weights_limit,
    weights_mirror, weights_skin, weights_smooth, weights_transfer,
};

use crate::body::read_body_spec;
use crate::read_any;
use rendom_core::{Error, Failure};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct RigOptions {
    pub bones_source: Option<PathBuf>,
    pub kind: Option<RigKind>,
    pub auto_fit: bool,
    pub smooth_passes: u32,
    pub canonical_rename: bool,
    pub bend_sheet: Option<PathBuf>,
}

impl Default for RigOptions {
    fn default() -> Self {
        Self {
            bones_source: None,
            kind: None,
            auto_fit: false,
            smooth_passes: 8,
            canonical_rename: true,
            bend_sheet: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RigReport {
    pub accepted: bool,
    pub skeleton_source: String,
    pub kind: Option<String>,
    pub auto_fitted: bool,
    pub renamed_joints: usize,
    pub seconds: f64,
    pub check: RigCheck,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub faults: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bend: Option<BendReport>,
    pub todo: Vec<String>,
}

/// Discover a sibling draft skeleton lying beside `input_path` (e.g. from external tools:
/// `<stem>_mia.glb`, `<stem>_unirig.glb`, `<stem>_skel.glb`, `<stem>.body.json`, or with
/// `_raw` / `_mesh` stripped from `<stem>`). Never calls external programs or hardcodes paths.
pub fn discover_sibling_draft(input_path: &Path, kind: Option<RigKind>) -> Option<PathBuf> {
    let parent = input_path.parent()?;
    let stem = input_path.file_stem()?.to_str()?;
    let base = stem
        .strip_suffix("_raw")
        .or_else(|| stem.strip_suffix("_mesh"))
        .or_else(|| stem.strip_suffix("_static"))
        .unwrap_or(stem);

    let suffixes: &[&str] = match kind {
        Some(RigKind::Human) => &["_mia.glb", "_unirig.glb", "_skel.glb", "_draft.glb", ".body.json"],
        Some(RigKind::Quadruped | RigKind::Bird) => {
            &["_unirig.glb", "_skel.glb", "_draft.glb", ".body.json", "_mia.glb"]
        }
        _ => &["_mia.glb", "_unirig.glb", "_skel.glb", "_draft.glb", ".body.json"],
    };

    let stems: Vec<&str> = if base == stem {
        vec![stem]
    } else {
        vec![stem, base]
    };

    for &suf in suffixes {
        for &st in &stems {
            let cand = parent.join(format!("{st}{suf}"));
            if cand.is_file() && cand != input_path {
                return Some(cand);
            }
        }
    }
    None
}

/// One-command workshop rigging: fit/load skeleton (explicit `--bones`, sibling draft, or built-in
/// `--as` template), bind with CPU geodesic Laplacian weights, canonicalize joint names, run
/// rig checks, optionally write a bend sheet, and summarize what (if anything) is left to do.
pub fn rig_mesh(
    input_path: &Path,
    mesh: &Mesh,
    opts: &RigOptions,
) -> Result<(Mesh, RigReport), Error> {
    let t0 = Instant::now();
    let mut out = mesh.clone();

    let (source_label, auto_fitted, skel) = if let Some(bones_path) = &opts.bones_source {
        let is_body_json = bones_path
            .to_str()
            .is_some_and(|s| s.to_ascii_lowercase().ends_with(".json"));
        if is_body_json {
            let spec = read_body_spec(bones_path)?;
            let s = if opts.auto_fit {
                auto_fit_body_spec(&spec, &out)?
            } else {
                skeleton_from_body_spec(&spec)?
            };
            (bones_path.to_string_lossy().replace('\\', "/"), opts.auto_fit, s)
        } else {
            let src_mesh = read_any(bones_path)?;
            let src_skel = src_mesh.skeleton.ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "model.rig",
                    format!("{} has no skeleton", bones_path.display()),
                    "pass a rigged GLB or a *.body.json file to --bones",
                )
            })?;
            let s = if opts.auto_fit {
                auto_fit_skeleton(&src_skel, &out)
            } else {
                src_skel
            };
            (bones_path.to_string_lossy().replace('\\', "/"), opts.auto_fit, s)
        }
    } else if let Some(draft_path) = discover_sibling_draft(input_path, opts.kind) {
        let is_body_json = draft_path
            .to_str()
            .is_some_and(|s| s.to_ascii_lowercase().ends_with(".json"));
        if is_body_json {
            let spec = read_body_spec(&draft_path)?;
            let s = auto_fit_body_spec(&spec, &out)?;
            (
                format!("draft:{}", draft_path.to_string_lossy().replace('\\', "/")),
                true,
                s,
            )
        } else {
            let src_mesh = read_any(&draft_path)?;
            let src_skel = src_mesh.skeleton.ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "model.rig",
                    format!("sibling draft {} has no skeleton", draft_path.display()),
                    "pass --bones explicitly or remove the invalid draft file",
                )
            })?;
            let s = if opts.auto_fit {
                auto_fit_skeleton(&src_skel, &out)
            } else {
                src_skel
            };
            (
                format!("draft:{}", draft_path.to_string_lossy().replace('\\', "/")),
                opts.auto_fit,
                s,
            )
        }
    } else if let Some(kind) = opts.kind {
        let spec = template_for_kind(kind);
        let s = auto_fit_body_spec(&spec, &out)?;
        (format!("template:{}", kind.as_str()), true, s)
    } else if let Some(existing) = out.skeleton.clone() {
        // Re-skin existing skeleton on `IN.glb` with clean geodesic weights!
        ("self".to_owned(), false, existing)
    } else {
        return Err(Error::new(
            Failure::Usage,
            "model.rig",
            "give --as human|quadruped|bird|hand or --bones FILE.body.json|SRC.glb",
            "rendom model rig IN.glb --as human --out OUT.glb",
        ));
    };

    // Canonicalize names BEFORE geodesic binding so anatomical midline & side guards see clean names.
    let mut renamed_joints = 0usize;
    let skel = if opts.canonical_rename {
        let mut tmp = out.clone();
        tmp.skeleton = Some(skel);
        let rep = joints_rename(&mut tmp, &[], true, opts.kind)?;
        renamed_joints = rep.renamed;
        tmp.skeleton.unwrap()
    } else {
        skel
    };

    // Bind mesh to skeleton with surface-geodesic Laplacian skinning (replaces any bad/rigid/NaN weights).
    bind_skeleton_geodesic(&mut out, &skel, opts.smooth_passes);

    let check = check_rig(&out).ok_or_else(|| {
        Error::new(
            Failure::Engine,
            "model.rig",
            "rig check failed after binding",
            "verify skeleton has at least one joint",
        )
    })?;

    let bend = match &opts.bend_sheet {
        Some(sheet_path) => {
            let preset = match opts.kind {
                Some(RigKind::Human) => BendPreset::Human,
                Some(RigKind::Quadruped) => BendPreset::Quadruped,
                Some(RigKind::Bird) => BendPreset::Bird,
                Some(RigKind::Hand) => BendPreset::Hand,
                None => BendPreset::Auto,
            };
            Some(render_bend_sheet(&out, preset, &[], sheet_path)?)
        }
        None => None,
    };

    // Actionable faults & "what is left to do" list (`accepted` is refused while any fault stands).
    let (faults, mut todo) = check.fault_messages_and_cures("OUT.glb");
    let accepted = !check.has_faults();
    if check.hanging_cloth_detected {
        todo.push(
            "Hanging coat/skirt detected: for film motion, simulate this cloth with `rendom scene cloth` (see `rendom guide wind`) instead of rigid leg skinning."
                .into(),
        );
    }
    if let Some(ref br) = bend
        && br.worst_stretch_ratio > 2.2
        && br.worst_stretch_ratio <= 3.0
    {
        todo.push(format!(
            "Bend sheet shows {:.2}x stretch near `{}` during {}; inspect sheet and smooth or reassign weights if needed.",
            br.worst_stretch_ratio,
            br.worst_tear_bone.as_deref().unwrap_or("joint"),
            br.worst_tear_pose
        ));
    }
    if todo.is_empty() {
        todo.push("Clean rig: ready for `rendom retarget map` or scene placement.".into());
    }

    Ok((
        out,
        RigReport {
            accepted,
            skeleton_source: source_label,
            kind: opts.kind.map(|k| k.as_str().to_owned()),
            auto_fitted,
            renamed_joints,
            seconds: t0.elapsed().as_secs_f64(),
            check,
            faults,
            bend,
            todo,
        },
    ))
}
