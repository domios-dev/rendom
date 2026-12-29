//! Contact sheets, comparisons, variants, scale sheets and `clip.json` sidecar data.
//!
//! Every visual generator operates purely on in-memory [`rendom_image::Image`] values and returns
//! deterministic sRGB `Rgb8` sheet images paired with structured JSON data. Disk PNG output is
//! isolated to [`io::write_sheet_png`] so it can be switched directly to `rendom-output` once its
//! PNG writer lands.

pub mod ab;
pub mod canvas;
pub mod clip;
pub mod compare;
pub mod contact;
pub mod edges;
pub mod font;
pub mod io;
pub mod knob;
pub mod scale;
pub mod variants;

pub use ab::{
    AbFrameMetric, AbLayout, AbSheetPage, AbSheetTile, AbVideoComposer, CropRectF,
    FollowCropTrack, MIN_TILE_SIDE_PX, build_ab_sheets, measure_panel_diff,
    resample_crop_to_rgb24, top_most_different,
};
pub use canvas::{Canvas, RectPx, Rgb};
pub use clip::{ClipMetadata, ClipQuality, ProbedClipInfo, probe_clip};
pub use compare::{
    ChangedRegion, CompareData, CompareOptions, CompareResult, IdLayerMap, LargestDifference,
    compare_frames, compare_images,
};
pub use contact::{
    ContactFrame, ContactSheetData, ContactSheetOptions, ContactSheetResult, StrikeMarker,
    TileRecord, build_contact_sheet, build_strike_sheet, recommended_step,
};
pub use edges::{
    AspectShape, EdgeFaultKind, EdgeFrameInput, EdgeRangeFinding, EdgeSide, EdgeStrip,
    EdgeStripFinding, EdgeZones, WorstEdgeTile, analyze_edge_frame, build_edge_sheet,
    compute_edge_zones, merge_edge_findings,
};
pub use io::{write_json_atomic, write_sheet_png, write_sheet_png_fast};
pub use knob::{
    KnobSheetData, KnobSheetOptions, KnobSheetResult, KnobTile, KnobTileRecord, build_knob_sheet,
};
pub use scale::{
    COLOR_HAND_BORDER, COLOR_HAND_FILL, COLOR_MODEL_PERSON, COLOR_OBJECT_BORDER,
    COLOR_OBJECT_FILL, COLOR_REAL_PERSON, COLOR_STONE_BORDER, COLOR_STONE_FILL, HAND_WIDTH_M,
    MeasuredPixels, PERSON_HEIGHT_M, PersonMeasure, ScaleBox, ScaleSheetData, ScaleSheetInput,
    ScaleSheetOptions, ScaleSheetResult, ScaleViewRects, StoneMeasure, StoneSpec,
    build_scale_sheet, class_allowed_range,
};
pub use variants::{
    VariantCardRecord, VariantDiff, VariantEntry, VariantSheetData, VariantSheetOptions,
    VariantSheetResult, build_variant_sheet,
};
