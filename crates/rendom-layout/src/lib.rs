//! Relations, deterministic solver, size classes, scene check, probe without pictures, camera by
//! intent, diff ("what moved") and summary (`scene show`).
//!
//! Pure functions on data: no command line, no files, no graphics card.
//! Produces plain [`rendom_scene::Scene`] values from authored [`LayoutScene`] descriptions.

pub mod camera;
pub mod diff;
pub mod find;
pub mod probe;
pub mod scale;
pub mod show;
pub mod solve;
pub mod spec;
pub mod surface;

pub use camera::{
    CameraSolveReport, MAX_WISH_ERROR, ScreenBox, WishResult, horizon_y_camera,
    largest_height, project_boxes_camera, solve_camera_intent, solve_screen_x,
};
pub use diff::{MovedObject, SceneDiff, diff_layouts};
pub use find::{FindQuery, FindResult, NearFilter, find_in_layout, find_in_scene};
pub use probe::{
    InFrame, NULL_BECAUSE_NO_PICTURE, ObjectProbe, RangeProbe, default_probe_targets, probe_at,
    probe_at_with_surfaces, probe_film_range, probe_film_shot, probe_layout_state, probe_range, probe_range_with_surfaces, probe_scene_at,
    probe_scene_at_with_surfaces, probe_scene_range, probe_scene_range_with_surfaces, probe_shot,
    probe_shot_with_surfaces,
};
pub use scale::{
    CLASSES, CONTACT_TOLERANCE_M, CheckReport, MAX_BLOCK_FRAME_PCT, OVERLAP_TOLERANCE_M,
    SizeClass, box_overlap_depth, check_layout, check_layout_with_surfaces, check_scene,
    check_scene_with_surfaces, footprint_overlap_share, lookup_class, object_world_box,
    world_box_aabb,
};
pub use show::{ObjectSummary, SceneSummary, summarize};
pub use solve::{SolvedLayout, nearest_names, scale_written, solve, solve_with_placement_tops, solve_with_surfaces};
pub use spec::{
    AlignSpec, CameraIntent, CameraSpec, InsideSpec, LayoutCameraKey, LayoutEase, LayoutGroup,
    LayoutObject, LayoutScene, LayoutShot, ParsedCamera, ScreenSpec, ShotCamera, SizeValue,
};
pub use surface::{SurfaceSampler, SurfaceTarget};
