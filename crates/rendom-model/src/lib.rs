//! Prepare static triangle models in metres for rendering.

mod atlas;
mod bevel;
pub mod body;
mod check;
mod deviation;
mod even;
pub mod foliage;
mod formula;
pub mod front_door;
mod from_views;
mod glb;
pub mod grow;
pub mod land;
mod light;
mod maps;
mod mixed;
mod paint;
mod part_conflicts;
mod parts;
mod parts_ball;
mod parts_flute;
mod parts_leaf;
mod planar;
pub mod plant;
mod quality;
mod regional;
mod regions;
mod relax;
mod relief;
mod repair;
pub mod rig_workshop;
mod round;
mod round_preview;
mod structured;
mod view;
mod view_maps;
mod views_in;

pub use atlas::{Atlas, FocusBox, UnwrapWeights, unwrap, unwrap_in_memory, unwrap_weighted};
pub use bevel::{Bevel, BevelReport, bevel};
pub use body::{
    BodyOptions, BodyReport, BodySpec as SkeletonBodySpec, BooleanMode, BuiltBody, CoatPattern,
    CoatSpec, EyeSpec, JointSpec, MotionKind, MotionSpec, ResolvedBody, Symmetry, VolumeKind,
    VolumeSpec, WhiskerSpec, build_body, read_body_spec, render_clay_sheet,
    render_silhouettes_sheet, render_wire_bend_sheet, rig_external_mesh, write_body_spec,
    write_skinned_glb,
};
pub use check::{
    Check, HardEdges, OpenedEdges, RazorPlace, check, check_opened_edges, detect_flat_fill_blocks,
    hard_edges,
};
pub use deviation::{ErrorPicture, ErrorRegion, error_picture};
pub use even::{Even, EvenOptions, Project, even};
pub use foliage::{
    FoliageOptions, FoliageReport, build_foliage, effective_surface_area,
    measure_orthographic_coverage_mesh, measure_orthographic_coverage_voxels, oct_to_dir,
};
pub use formula::{Formula, FormulaMaps, VectorSampler, formula_maps, project_formula};
pub use from_views::{
    BodyJoint, BodySpec, BodyVolume, CleanHeavyReport, FromViewsMethod, FromViewsOptions,
    FromViewsReport, clean_heavy, clean_heavy_refined, fit_skeleton_to_views, from_views_hull,
    from_views_skeleton,
};
pub use glb::{append_paint_to_glb, write};
pub use grow::{
    BudKind, EndSpec, GROW_SCHEMA, GrowNode, GrowReport, GrowSkeleton, GrowSpec, RootSeed,
    RuleSpan, SKELETON_SCHEMA, SkinProfile, SkinSpec, SurfaceField, ThicknessMode, ThicknessSpec,
    bark_repeat_score, grow_on, grow_skeleton, outline_similarity_4views, preset_spec,
    skin_skeleton_to_glb, write_bones_json,
};
pub use land::{
    AeolianMode, BakedRingTextures, BaseForm, BlendMode, ComposeMaskKind, CpuOnlyHooks,
    DualHeightField, DuneStyle, ErosionParams, FocusZone, GravityMode, GrowthKind, HeightGrid,
    HeightPicture, LAND_SCHEMA, LandGpuHooks, LandOutput, LandReport, LandSpec, LayerSpec,
    LodConfig, MaterialPreset, MaterialSpec, MeshBuild, NoiseMode, OverhangBake, OverhangKind,
    ResolvedMaterial, RingConfig, RingReport, ScatterOutput, ScatterSpec, TerrainIntegrity,
    build_land, build_land_with_hooks, export_maps_dir, measure_skyline_error, read_land_spec,
    verify_terrain_integrity, verify_terrain_integrity_with_bend, write_height16_png,
};
pub use light::{Light, Limit, auto_light, light};
pub use maps::{Maps, maps};
pub use mixed::{Mixed, mixed};
pub use paint::{Painted, paint_atlas, paint_views, views};
pub use part_conflicts::{FaceFight, FightKind, face_fights};
pub use parts::{
    Axis, BuiltPart, FittedPart, ModelMaterialSpec, ModelSpec, PartSpec, PartsReport, Placement,
    Primitive, Relation, Repeat, Wear, build_parts, fit_part_mesh, parts_slang, read_parts_spec,
    write_parts_spec,
};
pub use parts_ball::{BallParams, BallPolyhedron, bake_ball_leather_maps};
pub use parts_flute::FlutedShaftParams;
pub use parts_leaf::{LeafParams, VoluteParams};
pub use relief::{
    HeightImage, NormalImage, ReliefApplyOptions, ReliefCompressOptions, ReliefModelInput,
    ReliefReport, ReliefSurface, apply_relief_to_mesh, bake_relief_maps, bake_relief_maps_at,
    build_relief_mesh, compress_bas_relief, models_to_relief_height, normal_map_to_height,
};
pub use front_door::{
    ChangeOptions, ChangeReport, FinishOptions, FinishReport, HistoryEntry, LinkedScene,
    MANIFEST_SCHEMA, ModelManifest, NewOptions, NewReport, Provenance, PutOptions, PutReport,
    ShowReport, model_change, model_finish, model_new, model_put, model_show, recommend_way,
};
pub use planar::{Planar, planar};
pub use plant::{PlantKind, PlantOptions, PlantReport, SHEET_PROMPT_TEMPLATE, build_plant};
pub use quality::{TriangleQuality, triangle_quality};
pub use regional::{RegionMethod, RegionalChange, remesh_regions};
pub use regions::{Border, Region, RegionKind, Regions, region_picture, regions};
pub use relax::{Relaxed, relax};
pub use repair::{Repair, separate};
pub use rig_workshop::{
    AssignSelection, BendAudit, BendPreset, BendReport, ClothSelection, JointDeleteReport,
    JointInfo, JointMirrorReport, JointMoveReport, JointRenameReport, JointsShowReport,
    OutsideJoint, PoseOverride, RigCheck, RigKind, RigOptions, RigReport, SmoothRegion,
    WeightsClothReport, WeightsEditReport, WeightsSkinReport, WeightsTransferReport,
    audit_bend_poses, auto_fit_body_spec, auto_fit_skeleton, bind_skeleton_geodesic, check_rig,
    discover_sibling_draft, joints_delete, joints_mirror, joints_move, joints_rename, joints_show,
    render_bend_sheet, render_weights_heatmap, rig_mesh, skeleton_from_body_spec,
    template_for_kind, weights_assign, weights_cloth, weights_limit, weights_mirror, weights_skin,
    weights_smooth, weights_transfer,
};
pub use round::{History, Round, Settings, read_round, restore};
pub use round_preview::{
    BACKGROUND, BevelSpotCheck, PANEL, RegionTag, RoundMetrics, RoundPreview, RoundReference,
    SHADED_PANEL, Verdict, judge_model,
};
pub use view::{RimView, Silhouette, compare};
pub use view_maps::{
    DetailViewInput, ViewMapsOptions, ViewMapsReport, extract_hf_detail, project_views_to_maps,
    project_views_to_maps_with_details, raking_light_sheet, read_views_manifest, render_views,
    render_views_in_box,
};
pub use views_in::{
    CalibratedView, Consistency, OutlineAgreement, RgbaImage, VIEWS_IN_SCHEMA, ViewsInManifest,
    ViewsInOptions, align_view_to_mask, camera_axes, canonical_view_name, mask_iou, read_rgba_png,
    segment_foreground, signed_distance_2d, views_in,
};

use rendom_core::{Error, Failure};
use rendom_mesh::Mesh;
use std::io::Write;
use std::path::Path;

/// Export the Slang primitives used by standalone workshop formulas.
pub fn write_library(path: &Path) -> Result<(), Error> {
    save(path, include_bytes!("../forms/model-forms.slang"))
}

pub fn read(path: &Path) -> Result<Mesh, Error> {
    let model = Mesh::read(path)?;
    if model.skeleton.is_some() || !model.moments.is_empty() {
        return Err(refused(
            "the workshop works on one static surface",
            "export one pose or one baked frame",
        ));
    }
    if model.triangles.is_empty() {
        return Err(refused(
            "the model has no triangles",
            "supply a GLB with a static triangle surface",
        ));
    }
    Ok(model)
}

/// Read a static OR skinned single-moment GLB for inspection (`model check`).
pub fn read_any(path: &Path) -> Result<Mesh, Error> {
    let model = Mesh::read(path)?;
    if !model.moments.is_empty() {
        return Err(refused(
            "the workshop checks one pose, not multi-moment baked frames",
            "export one pose or a skeletal GLB",
        ));
    }
    if model.triangles.is_empty() {
        return Err(refused(
            "the model has no triangles",
            "supply a GLB with triangles",
        ));
    }
    Ok(model)
}

fn refused(message: impl Into<String>, next: &str) -> Error {
    Error::new(Failure::Refused, "model.surface", message, next)
}

pub(crate) fn save(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let error = |e: std::io::Error| {
        Error::new(
            Failure::Engine,
            "model.write",
            format!("{}: {e}", path.display()),
            "check the output path",
        )
    };
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(folder).map_err(error)?;
    let mut temporary = tempfile::NamedTempFile::new_in(folder).map_err(error)?;
    temporary.write_all(bytes).map_err(error)?;
    temporary.as_file().sync_all().map_err(error)?;
    rendom_files::replace(temporary.path(), path).map_err(error)
}

pub(crate) fn png(size: [u32; 2], pixels: &[u8]) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, size[0], size[1]);
    encoder.set_color(png::ColorType::Rgba);
    let error = |e: png::EncodingError| {
        Error::new(
            Failure::Engine,
            "model.png",
            e.to_string(),
            "check the image size",
        )
    };
    let mut writer = encoder.write_header().map_err(error)?;
    writer.write_image_data(pixels).map_err(error)?;
    writer.finish().map_err(error)?;
    Ok(bytes)
}
