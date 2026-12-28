//! Human brush kinematics, shot overpainting, and planned surface strokes on 3D models.

pub mod kinematics;
pub mod model_strokes;
pub mod overpaint;

pub use kinematics::{GestureScale, GestureSpec, HandPoint, synthesize_gesture};
pub use model_strokes::{
    ModelFocus, ModelPaintResult, ModelStrokeConfig, PaintedMaterialMaps, SurfaceFlow,
    paint_model_strokes, write_model_before_after_90_png,
};
pub use overpaint::{
    OverpaintBuffers, OverpaintConfig, OverpaintPlan, OverpaintRound, OverpaintStats,
    plan_overpaint_by_error, render_overpaint_material, render_overpaint_plan_map,
};

use serde::{Deserialize, Serialize};

/// Painting manner governing kinematics, ferrule geometry, and bristle splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Manner {
    #[default]
    Gouache,
    Ink,
}

impl Manner {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "gouache" | "flat" | "poster" | "matte" => Some(Self::Gouache),
            "ink" | "sumi" | "sumi-e" => Some(Self::Ink),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Gouache => "gouache",
            Self::Ink => "ink",
        }
    }

    /// How strongly the ferrule follows path tangent (`0` = fixed chisel azimuth, `1` = full lock).
    pub fn default_turn_follow(self) -> f32 {
        match self {
            Self::Gouache => 0.32,
            Self::Ink => 0.72,
        }
    }
}
