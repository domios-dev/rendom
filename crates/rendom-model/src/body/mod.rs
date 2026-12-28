//! Living forms from a skeleton-and-volumes file (`*.body.json`).
//!
//! One text file defines joints, thicknesses, muscle/fat volumes, symmetry, optional rigid
//! parts (eyes, whiskers), procedural coat, and procedural motions. Builds one closed,
//! star-free, rigged `.glb` at near (~12k) and far (~2k) budgets.

pub mod coat;
pub mod glb_skin;
pub mod motion;
pub mod preview;
pub mod remesh;
pub mod rig;
pub mod sdf;
pub mod spec;

pub use glb_skin::write_skinned_glb;
pub use preview::{render_clay_sheet, render_silhouettes_sheet, render_wire_bend_sheet};
pub use spec::{
    BodySpec, BooleanMode, CoatPattern, CoatSpec, EyeSpec, JointSpec, MotionKind, MotionSpec,
    ResolvedBody, Symmetry, VolumeKind, VolumeSpec, WhiskerSpec,
};

use crate::atlas::unwrap;
use crate::check::check;
use crate::quality::triangle_quality;
use crate::save;
use rendom_core::{Error, Failure};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BodyOptions {
    pub cell_m: Option<f32>,
    /// Target triangles for the near skin (None = keep raw dual-contouring mesh for rapid clay/silhouette iteration).
    pub target_triangles: Option<usize>,
    /// Optional target triangles for a matching far LOD skin (e.g. 2000).
    pub far_triangles: Option<usize>,
    pub remesh_passes: u32,
    pub enable_fur_tufts: bool,
    pub include_parts: bool,
    pub include_coat: bool,
    pub include_motions: bool,
    pub atlas_size: u32,
}

impl Default for BodyOptions {
    fn default() -> Self {
        Self {
            cell_m: None,
            target_triangles: Some(12_000),
            far_triangles: None,
            remesh_passes: 6,
            enable_fur_tufts: true,
            include_parts: true,
            include_coat: true,
            include_motions: true,
            atlas_size: 1024,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct BodyReport {
    pub name: String,
    pub joints: usize,
    pub heavy_triangles: usize,
    pub near_triangles: usize,
    pub near_stars: usize,
    pub near_closed: bool,
    pub near_weight_max_err: f32,
    pub far_triangles: Option<usize>,
    pub far_stars: Option<usize>,
    pub clips: Vec<String>,
    pub build_seconds: f64,
}

pub struct BuiltBody {
    pub resolved: ResolvedBody,
    pub heavy: Mesh,
    pub near: Mesh,
    pub far: Option<Mesh>,
    pub report: BodyReport,
}

pub fn read_body_spec(path: &Path) -> Result<BodySpec, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "model.body",
            format!("{}: {e}", path.display()),
            "supply an existing *.body.json file",
        )
    })?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    serde_json::from_str(text).map_err(|e| {
        Error::new(
            Failure::Refused,
            "model.body",
            format!("{}: {e}", path.display()),
            "fix the JSON syntax or fields in the body spec",
        )
    })
}

pub fn write_body_spec(path: &Path, spec: &BodySpec) -> Result<(), Error> {
    let text = serde_json::to_string_pretty(spec).map_err(|e| {
        Error::new(
            Failure::Engine,
            "model.body",
            e.to_string(),
            "check body spec values",
        )
    })?;
    save(path, text.as_bytes())
}

fn max_weight_sum_err(mesh: &Mesh) -> f32 {
    let Some(skel) = &mesh.skeleton else {
        return 0.0;
    };
    skel.weights
        .iter()
        .map(|w| (w.weights.iter().sum::<f32>() - 1.0).abs())
        .fold(0.0f32, f32::max)
}

/// Attach the skeleton, anatomical bone weights, optional glossy slit-pupil eyes, and optional
/// procedural motions from a [`BodySpec`] directly onto an existing external static mesh (`--mesh IN.glb`).
pub fn rig_external_mesh(
    spec: &BodySpec,
    external: &Mesh,
    include_eyes: bool,
    include_motions: bool,
) -> Result<(Mesh, BodyReport), Error> {
    let t0 = Instant::now();
    let resolved = spec.resolve()?;
    let field = sdf::BodyField::compile(&resolved, false);
    let mut mesh = external.clone();
    mesh.skeleton = None;
    let rigid_bindings = if include_eyes && !resolved.eyes.is_empty() {
        let mut eyes_only = resolved.clone();
        eyes_only.whiskers.clear();
        // External meshes already have sculpted & painted skin eyelids; nest glossy eyeballs inside them.
        let b = rig::append_anatomical_parts_ex(&mut mesh, &eyes_only, false);
        coat::paint_eye_texture(&mut mesh, &eyes_only)?;
        b
    } else {
        Vec::new()
    };
    rig::attach_skeleton(&mut mesh, &resolved, &field, &rigid_bindings);
    let mut clip_names = Vec::new();
    if include_motions && !resolved.motions.is_empty() {
        let clips = motion::build_motions(&resolved);
        clip_names = clips.iter().map(|c| c.name.clone()).collect();
        if let Some(skel) = &mut mesh.skeleton {
            skel.clips = clips;
        }
    }
    let audit = check(&mesh, 1024);
    let qual = triangle_quality(&mesh, None)?;
    let report = BodyReport {
        name: resolved.name.clone(),
        joints: resolved.joints.len(),
        heavy_triangles: mesh.triangles.len(),
        near_triangles: mesh.triangles.len(),
        near_stars: qual.stars,
        near_closed: audit.closed,
        near_weight_max_err: max_weight_sum_err(&mesh),
        far_triangles: None,
        far_stars: None,
        clips: clip_names,
        build_seconds: t0.elapsed().as_secs_f64(),
    };
    Ok((mesh, report))
}

/// Build a closed, rigged, optionally textured and animated living body from a [`BodySpec`].
pub fn build_body(spec: &BodySpec, options: &BodyOptions) -> Result<BuiltBody, Error> {
    let t0 = Instant::now();
    let resolved = spec.resolve()?;
    let field = sdf::BodyField::compile(&resolved, options.enable_fur_tufts);
    let cell = options.cell_m.unwrap_or(resolved.cell_m);

    // 1. Extract one closed heavy skin from the analytical skeleton+volumes SDF.
    let heavy = field.extract_skin(cell)?;
    let heavy_triangles = heavy.triangles.len();

    // 2. Retopologize near skin (or keep heavy for ultra-fast clay iteration).
    let mut near = if let Some(target) = options.target_triangles {
        remesh::remesh_body_skin(&heavy, &resolved, &field, target, options.remesh_passes)?
    } else {
        heavy.clone()
    };

    // 3. Unwrap skin UVs and paint procedural coat/fur maps BEFORE rigging (weights weld by position so seams never crack).
    if options.include_coat {
        let tmp_layout = std::env::temp_dir().join(format!("rendom-body-uv-{}.png", resolved.name));
        let (unwrapped, _) = unwrap(&near, options.atlas_size, 4, &tmp_layout)?;
        let _ = std::fs::remove_file(&tmp_layout);
        near = unwrapped;
        coat::paint_body_coat(&mut near, &resolved, options.atlas_size)?;
    }

    // 4. Append separate star-free anatomical parts (eyeballs with slit-pupil texture, closed whiskers).
    let rigid_bindings = if options.include_parts {
        let b = rig::append_anatomical_parts(&mut near, &resolved);
        if options.include_coat && !resolved.eyes.is_empty() {
            coat::paint_eye_texture(&mut near, &resolved)?;
        }
        b
    } else {
        Vec::new()
    };

    // 5. Attach skeleton & anatomical bone weights.
    rig::attach_skeleton(&mut near, &resolved, &field, &rigid_bindings);

    // 6. Generate procedural motions (sit, walk_in_place, walk_forward, bend_test).
    let mut clip_names = Vec::new();
    if options.include_motions && !resolved.motions.is_empty() {
        let clips = motion::build_motions(&resolved);
        clip_names = clips.iter().map(|c| c.name.clone()).collect();
        if let Some(skel) = &mut near.skeleton {
            skel.clips = clips;
        }
    }

    // 7. Optional far LOD (~2,000 tris) with the exact same skeleton, weights, and clips.
    let (far, far_tris, far_stars) = if let Some(far_target) = options.far_triangles {
        let mut fm = remesh::remesh_body_skin(&heavy, &resolved, &field, far_target, options.remesh_passes)?;
        if options.include_coat {
            let tmp_layout = std::env::temp_dir().join(format!("rendom-body-far-uv-{}.png", resolved.name));
            let (unwrapped, _) = unwrap(&fm, (options.atlas_size / 2).max(256), 4, &tmp_layout)?;
            let _ = std::fs::remove_file(&tmp_layout);
            fm = unwrapped;
            coat::paint_body_coat(&mut fm, &resolved, (options.atlas_size / 2).max(256))?;
        }
        let far_bindings = if options.include_parts && !resolved.eyes.is_empty() {
            // Keep eyes on far LOD (skip whiskers at distance to save tris).
            let mut no_whiskers = resolved.clone();
            no_whiskers.whiskers.clear();
            let b = rig::append_anatomical_parts(&mut fm, &no_whiskers);
            if options.include_coat {
                coat::paint_eye_texture(&mut fm, &no_whiskers)?;
            }
            b
        } else {
            Vec::new()
        };
        rig::attach_skeleton(&mut fm, &resolved, &field, &far_bindings);
        if let (Some(ns), Some(fs)) = (&near.skeleton, &mut fm.skeleton) {
            fs.clips = ns.clips.clone();
        }
        let fq = triangle_quality(&fm, None)?;
        let ft = fm.triangles.len();
        (Some(fm), Some(ft), Some(fq.stars))
    } else {
        (None, None, None)
    };

    let near_check = check(&near, options.atlas_size);
    let near_q = triangle_quality(&near, None)?;
    let report = BodyReport {
        name: resolved.name.clone(),
        joints: resolved.joints.len(),
        heavy_triangles,
        near_triangles: near.triangles.len(),
        near_stars: near_q.stars,
        near_closed: near_check.closed,
        near_weight_max_err: max_weight_sum_err(&near),
        far_triangles: far_tris,
        far_stars,
        clips: clip_names,
        build_seconds: t0.elapsed().as_secs_f64(),
    };

    Ok(BuiltBody {
        resolved,
        heavy,
        near,
        far,
        report,
    })
}
