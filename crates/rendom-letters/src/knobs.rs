//! Visual knobs, fine tuning, presets, validation and batch undo for lettering.
//!
//! Keeps the knob rule (what an author turns must show at once):
//! - At most seven primary knobs come first, each named by what one sees.
//! - Unit, range, default and one sentence stand once in code (`PRIMARY_KNOBS` / `FINE_KNOBS`).
//! - Wrong names or out-of-range values are refused with the nearest right one.
//! - Named presets provide starting points; many knobs in one batch are one revision with one undo.

use crate::error::refused;
use rendom_core::Error;
use serde::{Deserialize, Serialize};

/// Single-source metadata for one lettering knob.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnobSpec {
    /// Short visual name (`"weight"`, `"spacing"`, ...).
    pub name: &'static str,
    /// Unit shown to the user (`"%"`, `"x"`, `"stops"`, `"px/h"`, `"ratio"`).
    pub unit: &'static str,
    /// Lowest usable value.
    pub min: f32,
    /// Highest usable value.
    pub max: f32,
    /// Default value (centered perceptually between `min` and `max` for primary knobs).
    pub default: f32,
    /// One plain sentence saying what one sees when turning the knob.
    pub description: &'static str,
    /// `true` for the seven primary knobs, `false` for fine tuning.
    pub primary: bool,
}

/// The seven primary lettering knobs, in display order.
///
/// Every primary knob's `[min, max]` range is calibrated so `min`, `default`, and `max` are all
/// visually usable, `min -> default -> max` look like equal steps, and no knob spoils another.
pub const PRIMARY_KNOBS: &[KnobSpec] = &[
    KnobSpec {
        name: "weight",
        unit: "%",
        min: -1.0,
        max: 1.0,
        default: 0.0,
        description: "Thickens or thins every stroke in percent of letter height.",
        primary: true,
    },
    KnobSpec {
        name: "spacing",
        unit: "%",
        min: -2.5,
        max: 2.5,
        default: 0.0,
        description: "Tightens or opens the gap between letters in percent of letter height.",
        primary: true,
    },
    KnobSpec {
        name: "line_gap",
        unit: "x",
        min: 1.15,
        max: 1.85,
        default: 1.50,
        description: "Vertical distance from one baseline to the next in letter heights.",
        primary: true,
    },
    KnobSpec {
        name: "thickness",
        unit: "%",
        min: 4.0,
        max: 24.0,
        default: 14.0,
        description: "Depth of solid extruded letters in percent of letter height.",
        primary: true,
    },
    KnobSpec {
        name: "bevel",
        unit: "%",
        min: 0.0,
        max: 2.0,
        default: 1.0,
        description: "Rounded edge width along solid letter faces in percent of letter height.",
        primary: true,
    },
    KnobSpec {
        name: "glow",
        unit: "stops",
        min: 0.0,
        max: 2.0,
        default: 1.0,
        description: "Brightness of a lit sign from matte unlit to luminous glow.",
        primary: true,
    },
    KnobSpec {
        name: "halo",
        unit: "%",
        min: 0.5,
        max: 4.5,
        default: 2.5,
        description: "Soft reach of the glow around each stroke in percent of letter height.",
        primary: true,
    },
];

/// Secondary fine-tuning knobs with safe defaults.
pub const FINE_KNOBS: &[KnobSpec] = &[
    KnobSpec {
        name: "resolution",
        unit: "px/h",
        min: 64.0,
        max: 512.0,
        default: 220.0,
        description: "Distance-layer grid samples per capital letter height.",
        primary: false,
    },
    KnobSpec {
        name: "padding",
        unit: "x",
        min: 0.15,
        max: 1.0,
        default: 0.35,
        description: "Empty border around the text box in letter heights.",
        primary: false,
    },
    KnobSpec {
        name: "point_spacing",
        unit: "%",
        min: 1.5,
        max: 12.0,
        default: 4.5,
        description: "Target gap between scattered points in percent of letter height.",
        primary: false,
    },
    KnobSpec {
        name: "curve_tolerance",
        unit: "%",
        min: 0.02,
        max: 0.50,
        default: 0.06,
        description: "Maximum curve flattening deviation in percent of letter height.",
        primary: false,
    },
    KnobSpec {
        name: "safe_margin",
        unit: "%",
        min: 0.0,
        max: 20.0,
        default: 5.0,
        description: "Inner safe-title border in percent of frame width and height.",
        primary: false,
    },
    KnobSpec {
        name: "contrast_floor",
        unit: "ratio",
        min: 1.5,
        max: 10.0,
        default: 3.0,
        description: "Minimum luminance contrast ratio before a weak-ground warning fires.",
        primary: false,
    },
];

/// Looks up a knob specification by exact name across primary and fine-tuning knobs.
pub fn knob_spec(name: &str) -> Option<&'static KnobSpec> {
    PRIMARY_KNOBS
        .iter()
        .chain(FINE_KNOBS.iter())
        .find(|spec| spec.name == name)
}

/// Returns all knobs (primary first, then fine tuning).
pub fn all_knobs() -> Vec<&'static KnobSpec> {
    PRIMARY_KNOBS.iter().chain(FINE_KNOBS.iter()).collect()
}

/// Named starting points for lettering settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    /// Balanced neutral starting point (all primary knobs at default).
    Default,
    /// Warm luminous sign in a dark sky, matching the winter board style.
    GlowSign,
    /// Solid extruded bevelled letters that cast clear shadows.
    SolidCarved,
    /// Crisp thin title plaque with subtle edge catch.
    FlatPlaque,
    /// Light open handwritten strokes for writing clips.
    Handwritten,
}

impl Preset {
    /// All named presets.
    pub const ALL: [Self; 5] = [
        Self::Default,
        Self::GlowSign,
        Self::SolidCarved,
        Self::FlatPlaque,
        Self::Handwritten,
    ];

    /// Stable preset name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::GlowSign => "glow_sign",
            Self::SolidCarved => "solid_carved",
            Self::FlatPlaque => "flat_plaque",
            Self::Handwritten => "handwritten",
        }
    }

    /// Parses a preset by name, suggesting the nearest valid preset on failure.
    pub fn parse(name: &str) -> Result<Self, Error> {
        Self::ALL
            .iter()
            .copied()
            .find(|p| p.name() == name)
            .ok_or_else(|| {
                let nearest = nearest_name(name, Self::ALL.iter().map(|p| p.name()));
                refused(
                    "letters.invalid_preset",
                    format!("unknown lettering preset \"{name}\"; nearest is \"{nearest}\""),
                    format!("choose one of: default, glow_sign, solid_carved, flat_plaque, handwritten (try \"{nearest}\")"),
                )
            })
    }
}

/// Secondary fine-tuning parameters with safe defaults.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FineTuning {
    /// Distance-layer grid samples per capital letter height.
    pub resolution: f32,
    /// Empty border around the text box in letter heights.
    pub padding: f32,
    /// Target gap between scattered points in percent of letter height.
    pub point_spacing: f32,
    /// Maximum curve flattening deviation in percent of letter height.
    pub curve_tolerance: f32,
    /// Inner safe-title border in percent of frame width and height.
    pub safe_margin: f32,
    /// Minimum luminance contrast ratio before a weak-ground warning fires.
    pub contrast_floor: f32,
}

impl Default for FineTuning {
    fn default() -> Self {
        Self {
            resolution: 220.0,
            padding: 0.35,
            point_spacing: 4.5,
            curve_tolerance: 0.06,
            safe_margin: 5.0,
            contrast_floor: 3.0,
        }
    }
}

/// All lettering settings: seven primary knobs first, then fine tuning.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LetteringSettings {
    /// Thickens or thins every stroke in percent of letter height (`[-1.0, 1.0]`).
    pub weight: f32,
    /// Tightens or opens the gap between letters in percent of letter height (`[-2.5, 2.5]`).
    pub spacing: f32,
    /// Vertical distance from one baseline to the next in letter heights (`[1.15, 1.85]`).
    pub line_gap: f32,
    /// Depth of solid extruded letters in percent of letter height (`[4.0, 24.0]`).
    pub thickness: f32,
    /// Rounded edge width along solid letter faces in percent of letter height (`[0.0, 2.0]`).
    pub bevel: f32,
    /// Brightness of a lit sign in stops (`[0.0, 2.0]`).
    pub glow: f32,
    /// Soft reach of the glow around each stroke in percent of letter height (`[0.5, 4.5]`).
    pub halo: f32,
    /// Fine-tuning settings kept out of the first seven.
    #[serde(default)]
    pub fine: FineTuning,
}

impl Default for LetteringSettings {
    fn default() -> Self {
        Self {
            weight: 0.0,
            spacing: 0.0,
            line_gap: 1.50,
            thickness: 14.0,
            bevel: 1.0,
            glow: 1.0,
            halo: 2.5,
            fine: FineTuning::default(),
        }
    }
}

impl LetteringSettings {
    /// Creates settings from a named starting point.
    pub fn from_preset(preset: Preset) -> Self {
        match preset {
            Preset::Default => Self::default(),
            Preset::GlowSign => Self {
                weight: 0.25,
                spacing: 0.0,
                line_gap: 1.48,
                thickness: 6.0,
                bevel: 0.5,
                glow: 1.35,
                halo: 3.0,
                fine: FineTuning::default(),
            },
            Preset::SolidCarved => Self {
                weight: 0.35,
                spacing: 0.4,
                line_gap: 1.50,
                thickness: 18.0,
                bevel: 1.2,
                glow: 0.0,
                halo: 1.5,
                fine: FineTuning::default(),
            },
            Preset::FlatPlaque => Self {
                weight: 0.0,
                spacing: 0.5,
                line_gap: 1.45,
                thickness: 4.5,
                bevel: 0.4,
                glow: 0.0,
                halo: 1.0,
                fine: FineTuning::default(),
            },
            Preset::Handwritten => Self {
                weight: 0.0,
                spacing: 0.0,
                line_gap: 1.55,
                thickness: 8.0,
                bevel: 0.6,
                glow: 0.8,
                halo: 2.0,
                fine: FineTuning::default(),
            },
        }
    }

    /// Reads any knob value by name.
    pub fn get(&self, name: &str) -> Result<f32, Error> {
        match name {
            "weight" => Ok(self.weight),
            "spacing" => Ok(self.spacing),
            "line_gap" => Ok(self.line_gap),
            "thickness" => Ok(self.thickness),
            "bevel" => Ok(self.bevel),
            "glow" => Ok(self.glow),
            "halo" => Ok(self.halo),
            "resolution" => Ok(self.fine.resolution),
            "padding" => Ok(self.fine.padding),
            "point_spacing" => Ok(self.fine.point_spacing),
            "curve_tolerance" => Ok(self.fine.curve_tolerance),
            "safe_margin" => Ok(self.fine.safe_margin),
            "contrast_floor" => Ok(self.fine.contrast_floor),
            _ => Err(unknown_knob(name)),
        }
    }

    /// Sets one knob by name after validating name and range.
    pub fn set(&mut self, name: &str, value: f32) -> Result<(), Error> {
        let Some(spec) = knob_spec(name) else {
            return Err(unknown_knob(name));
        };
        validate_knob_value(spec, value)?;
        match name {
            "weight" => self.weight = value,
            "spacing" => self.spacing = value,
            "line_gap" => self.line_gap = value,
            "thickness" => self.thickness = value,
            "bevel" => self.bevel = value,
            "glow" => self.glow = value,
            "halo" => self.halo = value,
            "resolution" => self.fine.resolution = value,
            "padding" => self.fine.padding = value,
            "point_spacing" => self.fine.point_spacing = value,
            "curve_tolerance" => self.fine.curve_tolerance = value,
            "safe_margin" => self.fine.safe_margin = value,
            "contrast_floor" => self.fine.contrast_floor = value,
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Returns a copy with one knob changed.
    pub fn with_knob(mut self, name: &str, value: f32) -> Result<Self, Error> {
        self.set(name, value)?;
        Ok(self)
    }

    /// Applies a batch of knob changes atomically; either every change holds or none do.
    pub fn apply_batch(&mut self, edits: &[(&str, f32)]) -> Result<(), Error> {
        let mut next = *self;
        let mut errors = Vec::new();
        for &(name, value) in edits {
            if let Err(err) = next.set(name, value) {
                errors.push(err);
            }
        }
        if let Some(err) = Error::all(errors) {
            return Err(err);
        }
        *self = next;
        Ok(())
    }

    /// Validates every knob against its declared range.
    pub fn check(&self) -> Result<(), Error> {
        let mut errors = Vec::new();
        for spec in PRIMARY_KNOBS.iter().chain(FINE_KNOBS.iter()) {
            let value = self.get(spec.name).expect("known knob");
            if let Err(err) = validate_knob_value(spec, value) {
                errors.push(err);
            }
        }
        match Error::all(errors) {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Effective bevel in metres, safely bounded inside half the extrusion thickness so high bevel
    /// never spoils thin letters.
    pub fn effective_bevel_m(&self, height_m: f32) -> f32 {
        let raw = height_m * (self.bevel * 0.01);
        let max_safe = height_m * (self.thickness * 0.01) * 0.42;
        raw.min(max_safe)
    }

    /// Effective stroke weight offset in metres.
    pub fn weight_offset_m(&self, height_m: f32) -> f32 {
        height_m * (self.weight * 0.01)
    }

    /// Effective extrusion depth in metres.
    pub fn thickness_m(&self, height_m: f32) -> f32 {
        height_m * (self.thickness * 0.01)
    }

    /// Effective glow halo spread in metres.
    pub fn halo_m(&self, height_m: f32) -> f32 {
        height_m * (self.halo * 0.01)
    }
}

/// Revision history for lettering settings: a batch of knob changes is one revision with one undo.
#[derive(Debug, Clone, PartialEq)]
pub struct KnobHistory {
    revisions: Vec<LetteringSettings>,
}

impl KnobHistory {
    /// Starts a history from an initial setting or preset.
    pub fn new(initial: LetteringSettings) -> Self {
        Self {
            revisions: vec![initial],
        }
    }

    /// Current active settings.
    pub fn current(&self) -> &LetteringSettings {
        self.revisions.last().expect("at least one revision")
    }

    /// Current revision index (0 for the initial state).
    pub fn revision(&self) -> usize {
        self.revisions.len() - 1
    }

    /// Applies many knob changes as one single revision.
    pub fn apply_batch(&mut self, edits: &[(&str, f32)]) -> Result<usize, Error> {
        let mut next = *self.current();
        next.apply_batch(edits)?;
        self.revisions.push(next);
        Ok(self.revision())
    }

    /// Undoes the entire last batch in one step. Returns `false` if already at revision 0.
    pub fn undo(&mut self) -> bool {
        if self.revisions.len() <= 1 {
            return false;
        }
        self.revisions.pop();
        true
    }
}

fn validate_knob_value(spec: &KnobSpec, value: f32) -> Result<(), Error> {
    if !value.is_finite() {
        return Err(refused(
            "letters.knob_out_of_range",
            format!(
                "knob \"{}\" value is not a finite number; valid range is {}..={} {}",
                spec.name, spec.min, spec.max, spec.unit
            ),
            format!(
                "set {} to its default {} {}",
                spec.name, spec.default, spec.unit
            ),
        ));
    }
    if value < spec.min || value > spec.max {
        let clamped = value.clamp(spec.min, spec.max);
        return Err(refused(
            "letters.knob_out_of_range",
            format!(
                "knob \"{}\" = {} {} is outside {}..={} {}; nearest valid value is {} {}",
                spec.name, value, spec.unit, spec.min, spec.max, spec.unit, clamped, spec.unit
            ),
            format!("set {} to {}", spec.name, clamped),
        ));
    }
    Ok(())
}

fn unknown_knob(name: &str) -> Error {
    let nearest = nearest_name(
        name,
        PRIMARY_KNOBS
            .iter()
            .chain(FINE_KNOBS.iter())
            .map(|k| k.name),
    );
    let primary_list: Vec<&str> = PRIMARY_KNOBS.iter().map(|k| k.name).collect();
    refused(
        "letters.invalid_knob",
        format!("unknown lettering knob \"{name}\"; nearest is \"{nearest}\""),
        format!(
            "use \"{nearest}\" (primary knobs: {})",
            primary_list.join(", ")
        ),
    )
}

fn nearest_name<'a>(query: &str, candidates: impl Iterator<Item = &'a str>) -> &'a str {
    candidates
        .min_by_key(|cand| edit_distance(query, cand))
        .unwrap_or("weight")
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}
