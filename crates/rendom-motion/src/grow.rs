//! Ecological plant growing rules for landscapes and forests.
//!
//! Places trees, shrubs, and ground cover across a heightfield using deterministic ecological
//! rules: elevation band and alpine tree line, terrain slope, sun aspect, water and river
//! exclusion, topographic wetness, open paths, inter-plant spacing, nurse/young-around-old
//! clustering, stand-density variant selection, and composition overrides (clearing/boost masks
//! and hand-placed hero plants that always overrule the procedural rules).
//!
//! Same seed and inputs always produce bit-identical tables.

use rendom_core::math::{Turn, Vec3, normalize};
use rendom_core::{Column, Error, Failure, Table, random};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Regular 2D elevation grid in world metres (`row 0 = max_y` north, matching `rendom model land`).
#[derive(Debug, Clone)]
pub struct HeightField {
    /// Grid columns (`>= 2`).
    pub width: u32,
    /// Grid rows (`>= 2`).
    pub height: u32,
    /// World XY extent `[min_x, min_y, max_x, max_y]` in metres.
    pub bounds: [f32; 4],
    /// Elevation in metres at each cell, row-major (`y * width + x`, row 0 = `max_y`).
    pub heights: Vec<f32>,
    /// Optional wetness mask `[0, 1]` (row-major). When `None`, derived from topographic concavity.
    pub wetness: Option<Vec<f32>>,
    /// Optional wind exposure mask `[0, 1]` (row-major).
    pub wind: Option<Vec<f32>>,
    /// Optional painted composition mask `[0, 1]` (`0` clear, `0.5` neutral, `1` boost).
    pub compose_mask: Option<Vec<f32>>,
}

impl HeightField {
    /// Validates grid dimensions and buffer sizes.
    pub fn validate(&self) -> Result<(), Error> {
        if self.width < 2 || self.height < 2 {
            return Err(refused(
                "grow.heightfield",
                format!("heightfield {}x{} must be at least 2x2", self.width, self.height),
                "supply a heightfield with at least 2x2 samples",
            ));
        }
        let expected = (self.width as usize) * (self.height as usize);
        if self.heights.len() != expected {
            return Err(refused(
                "grow.heightfield",
                format!("heightfield has {} samples, expected {expected}", self.heights.len()),
                "match height buffer length to width * height",
            ));
        }
        if !(self.bounds[2] > self.bounds[0] && self.bounds[3] > self.bounds[1]) {
            return Err(refused(
                "grow.bounds",
                format!("invalid bounds {:?}", self.bounds),
                "give [min_x, min_y, max_x, max_y] with max > min",
            ));
        }
        for (label, opt) in [
            ("wetness", &self.wetness),
            ("wind", &self.wind),
            ("compose_mask", &self.compose_mask),
        ] {
            if let Some(buf) = opt
                && buf.len() != expected
            {
                return Err(refused(
                    "grow.mask_size",
                    format!("{label} mask has {} samples, expected {expected}", buf.len()),
                    "resize mask to match heightfield dimensions",
                ));
            }
        }
        Ok(())
    }

    fn grid_coords(&self, x: f32, y: f32) -> (f32, f32) {
        let u = ((x - self.bounds[0]) / (self.bounds[2] - self.bounds[0])).clamp(0.0, 1.0);
        let v = ((self.bounds[3] - y) / (self.bounds[3] - self.bounds[1])).clamp(0.0, 1.0);
        (u * (self.width - 1) as f32, v * (self.height - 1) as f32)
    }

    fn sample_buf(&self, buf: &[f32], x: f32, y: f32) -> f32 {
        let (fx, fy) = self.grid_coords(x, y);
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let w = self.width as usize;
        let v00 = buf[y0 as usize * w + x0 as usize];
        let v10 = buf[y0 as usize * w + x1 as usize];
        let v01 = buf[y1 as usize * w + x0 as usize];
        let v11 = buf[y1 as usize * w + x1 as usize];
        let top = v00 + (v10 - v00) * tx;
        let bot = v01 + (v11 - v01) * tx;
        top + (bot - top) * ty
    }

    /// Bilinear terrain elevation in metres at world `(x, y)`.
    pub fn sample_height(&self, x: f32, y: f32) -> f32 {
        self.sample_buf(&self.heights, x, y)
    }

    /// Cell size `(dx, dy)` in metres.
    pub fn cell_size(&self) -> (f32, f32) {
        (
            (self.bounds[2] - self.bounds[0]) / (self.width - 1) as f32,
            (self.bounds[3] - self.bounds[1]) / (self.height - 1) as f32,
        )
    }

    /// Outward terrain surface normal (Z-up) and slope angle in degrees at `(x, y)`.
    pub fn sample_normal_and_slope(&self, x: f32, y: f32) -> (Vec3, f32) {
        let (dx, dy) = self.cell_size();
        let step_x = dx.max(0.25);
        let step_y = dy.max(0.25);
        let hx0 = self.sample_height(x - step_x, y);
        let hx1 = self.sample_height(x + step_x, y);
        let hy0 = self.sample_height(x, y - step_y);
        let hy1 = self.sample_height(x, y + step_y);
        let dzdx = (hx1 - hx0) / (2.0 * step_x);
        let dzdy = (hy1 - hy0) / (2.0 * step_y);
        let n = normalize([-dzdx, -dzdy, 1.0]);
        let slope_deg = n[2].clamp(-1.0, 1.0).acos().to_degrees();
        (n, slope_deg)
    }

    /// Topographic wetness in `[0, 1]`. Uses supplied wetness buffer or local concavity.
    pub fn sample_wetness(&self, x: f32, y: f32) -> f32 {
        if let Some(buf) = &self.wetness {
            return self.sample_buf(buf, x, y).clamp(0.0, 1.0);
        }
        let (dx, dy) = self.cell_size();
        let r = (dx.max(dy) * 2.0).max(1.0);
        let hc = self.sample_height(x, y);
        let avg = 0.25
            * (self.sample_height(x - r, y)
                + self.sample_height(x + r, y)
                + self.sample_height(x, y - r)
                + self.sample_height(x, y + r));
        // Positive (avg - hc) means a concave hollow that collects water.
        let conc = (avg - hc) / (r * 0.25);
        (0.5 + conc * 0.5).clamp(0.0, 1.0)
    }

    /// Painted composition mask in `[0, 1]` (`0.5` when absent).
    pub fn sample_compose_mask(&self, x: f32, y: f32) -> f32 {
        self.compose_mask
            .as_deref()
            .map_or(0.5, |buf| self.sample_buf(buf, x, y).clamp(0.0, 1.0))
    }
}

/// Polyline corridor (river channel or walking path) that excludes plants.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolylineZone {
    /// Optional human name.
    #[serde(default)]
    pub name: String,
    /// Ordered `[x, y]` vertices in world metres.
    pub points: Vec<[f32; 2]>,
    /// Half-width of the channel or path in metres.
    pub half_width_m: f32,
    /// Additional clearance margin outside the channel/path edge in metres.
    #[serde(default)]
    pub margin_m: f32,
}

impl PolylineZone {
    /// Returns the shortest distance in metres from `(x, y)` to this polyline.
    pub fn distance(&self, x: f32, y: f32) -> f32 {
        if self.points.is_empty() {
            return f32::INFINITY;
        }
        if self.points.len() == 1 {
            let dx = x - self.points[0][0];
            let dy = y - self.points[0][1];
            return (dx * dx + dy * dy).sqrt();
        }
        let mut best = f32::INFINITY;
        for seg in self.points.windows(2) {
            let d = point_segment_dist([x, y], seg[0], seg[1]);
            if d < best {
                best = d;
            }
        }
        best
    }

    /// True if `(x, y)` falls inside the excluded zone (`half_width_m + margin_m`).
    pub fn excludes(&self, x: f32, y: f32) -> bool {
        self.distance(x, y) <= (self.half_width_m + self.margin_m).max(0.0)
    }
}

/// Composition mask action that overrules ecological placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskKind {
    /// Hard clearing: removes all matching species inside the core.
    Clear,
    /// Soft suppression: multiplies density by `(1 - strength)`.
    Suppress,
    /// Soft/hard boost: multiplies density by `(1 + strength * 3)`.
    Boost,
}

/// Geometric shape of a composition override zone.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum ZoneShape {
    Circle {
        at: [f32; 2],
        radius_m: f32,
        #[serde(default)]
        feather_m: f32,
    },
    Box {
        min: [f32; 2],
        max: [f32; 2],
        #[serde(default)]
        feather_m: f32,
    },
}

/// Composition rule override (clearing, calm rest zone, or focal grove boost).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaskZone {
    #[serde(default)]
    pub name: String,
    pub kind: MaskKind,
    #[serde(flatten)]
    pub shape: ZoneShape,
    /// Influence in `[0, 1]` (default `1.0`).
    #[serde(default = "default_one")]
    pub strength: f32,
    /// Species names affected (empty means every species).
    #[serde(default)]
    pub species: Vec<String>,
}

impl MaskZone {
    /// Smooth weight in `[0, 1]` at world `(x, y)`.
    pub fn weight(&self, x: f32, y: f32) -> f32 {
        let (signed_dist, feather) = match self.shape {
            ZoneShape::Circle {
                at,
                radius_m,
                feather_m,
            } => {
                let d = ((x - at[0]).powi(2) + (y - at[1]).powi(2)).sqrt();
                (d - radius_m, feather_m)
            }
            ZoneShape::Box {
                min,
                max,
                feather_m,
            } => {
                let dx = (min[0] - x).max(0.0).max(x - max[0]);
                let dy = (min[1] - y).max(0.0).max(y - max[1]);
                let outside = (dx * dx + dy * dy).sqrt();
                if outside > 0.0 {
                    (outside, feather_m)
                } else {
                    let inside = (x - min[0])
                        .min(max[0] - x)
                        .min(y - min[1])
                        .min(max[1] - y);
                    (-inside, feather_m)
                }
            }
        };
        if signed_dist <= 0.0 {
            1.0
        } else if feather > 1e-4 && signed_dist < feather {
            let t = 1.0 - signed_dist / feather;
            t * t * (3.0 - 2.0 * t)
        } else {
            0.0
        }
    }

    fn applies_to(&self, species: &str) -> bool {
        self.species.is_empty() || self.species.iter().any(|s| s == species)
    }
}

/// Hand-placed hero tree or plant that overrules ecological placement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroPlant {
    pub species: String,
    pub at: [f32; 2],
    #[serde(default)]
    pub variant: u32,
    #[serde(default = "default_one")]
    pub scale: f32,
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default)]
    pub lean: [f32; 2],
    #[serde(default)]
    pub sink_m: f32,
    /// Minimum radius kept clear of procedural neighbours around this hero.
    #[serde(default = "default_hero_clear")]
    pub clear_radius_m: f32,
    /// When `true` (default), places even if slope/tree-line/mask rules would reject it.
    #[serde(default = "default_true")]
    pub force: bool,
}

/// Vegetation vertical stratum (determines which spacing grid applies).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PlantLayer {
    #[default]
    Canopy,
    Understory,
    Ground,
}

/// Clustering of young trees or shade plants around mature parent trees.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NurseryRule {
    /// Parent species names to cluster near (empty means any already-placed canopy tree).
    #[serde(default)]
    pub parent_species: Vec<String>,
    /// Radius around a parent tree in metres.
    pub radius_m: f32,
    /// Extra probability multiplier near a parent (`0.0` = no effect, `3.0` = 4x more likely).
    #[serde(default = "default_two")]
    pub boost: f32,
    /// Scale multiplier when placed as a young tree inside a nurse ring (e.g. `0.55`).
    #[serde(default = "default_one")]
    pub young_scale_factor: f32,
}

/// Ecological growing rules for one plant species.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeciesRule {
    pub name: String,
    #[serde(default)]
    pub layer: PlantLayer,
    /// Number of variants (`0..variants`) selected across placements.
    #[serde(default = "default_u32_one")]
    pub variants: u32,
    /// Target number of plants to place.
    pub count: u32,
    /// Minimum elevation in metres (inclusive).
    #[serde(default = "default_neg_inf")]
    pub min_height_m: f32,
    /// Maximum elevation in metres (inclusive; further capped by global `tree_line_m` for canopy).
    #[serde(default = "default_pos_inf")]
    pub max_height_m: f32,
    /// Minimum terrain slope in degrees.
    #[serde(default)]
    pub min_slope_deg: f32,
    /// Maximum terrain slope in degrees.
    #[serde(default = "default_max_slope")]
    pub max_slope_deg: f32,
    /// Sun-facing aspect preference: `-1.0` shaded north slopes, `0.0` neutral, `+1.0` sunlit south slopes.
    #[serde(default)]
    pub sun_preference: f32,
    /// Weight of aspect preference in `[0, 1]`.
    #[serde(default)]
    pub sun_strength: f32,
    /// Minimum wetness in `[0, 1]`.
    #[serde(default)]
    pub min_wetness: f32,
    /// Maximum wetness in `[0, 1]`.
    #[serde(default = "default_one")]
    pub max_wetness: f32,
    /// Preferred wetness in `[0, 1]` (optional soft peak).
    #[serde(default)]
    pub wetness_preference: Option<f32>,
    /// Minimum stem-to-stem distance in metres within the same stratum.
    #[serde(default = "default_spacing")]
    pub min_spacing_m: f32,
    /// Scale range `[min, max]`.
    #[serde(default = "default_scale_range")]
    pub scale_range: [f32; 2],
    /// Stunting strength near `tree_line_m` (`0.0` none, `0.65` shrinks to 35% height at tree line).
    #[serde(default = "default_stunt")]
    pub tree_line_stunt: f32,
    /// Vertical sink into terrain in metres to prevent floating roots on slopes.
    #[serde(default = "default_sink")]
    pub sink_m: f32,
    /// Downslope lean factor (`0.0` upright, `0.35` moderate mountain-slope lean).
    #[serde(default)]
    pub lean_on_slope: f32,
    /// Fraction of surface-normal tilt (`0.0` vertical trees, `0.8` ground cushions/moss).
    #[serde(default)]
    pub align_to_slope: f32,
    /// Optional clustering near older/canopy trees.
    #[serde(default)]
    pub nursery: Option<NurseryRule>,
    /// Optional variant index preferred in dense stands (e.g. bare-lower-trunk tree).
    #[serde(default)]
    pub dense_variant: Option<u32>,
    /// Local canopy neighbour count threshold for switching to `dense_variant`.
    #[serde(default = "default_dense_neighbors")]
    pub dense_neighbors: u32,
    /// Optional per-axis colour jitter amplitude around `[1, 1, 1]`.
    #[serde(default = "default_colour_jitter")]
    pub colour_jitter: [f32; 3],
    /// Optional explicit XY search bounds `[min_x, min_y, max_x, max_y]`.
    #[serde(default)]
    pub bounds: Option<[f32; 4]>,
}

/// Complete specification for growing a forest or plant community (`rendom.grow/1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrowSpec {
    #[serde(default = "default_schema")]
    pub schema: String,
    #[serde(default = "default_u32_one")]
    pub seed: u32,
    /// Optional global XY bounds overriding heightfield bounds.
    #[serde(default)]
    pub bounds: Option<[f32; 4]>,
    /// Sun azimuth in degrees (0 = +Y north, 90 = +X east, 180 = -Y south, 270 = -X west).
    #[serde(default = "default_sun_azimuth")]
    pub sun_azimuth_deg: f32,
    /// Hard water surface elevation in metres; no plant grows at or below this height.
    #[serde(default)]
    pub water_level_m: Option<f32>,
    /// Alpine tree line in metres; canopy trees thin out across `tree_line_fade_m` and stop here.
    #[serde(default)]
    pub tree_line_m: Option<f32>,
    /// Transition band below `tree_line_m` in metres.
    #[serde(default = "default_treeline_fade")]
    pub tree_line_fade_m: f32,
    /// River channels excluding plants.
    #[serde(default)]
    pub rivers: Vec<PolylineZone>,
    /// Paths and trails kept clear of plants.
    #[serde(default)]
    pub paths: Vec<PolylineZone>,
    /// Composition masks (clearings, calm rest spaces, focal boosts) overruling ecological rules.
    #[serde(default)]
    pub overrides: Vec<MaskZone>,
    /// Hand-placed hero trees/plants overruling ecological rules.
    #[serde(default)]
    pub heroes: Vec<HeroPlant>,
    /// Species definitions evaluated in order (canopy first, then understory, then ground).
    pub species: Vec<SpeciesRule>,
}

/// One placed plant instance in world space.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    pub id: u32,
    pub place: Vec3,
    pub turn: Turn,
    pub scale: f32,
    pub variant: u32,
    pub seed: u32,
    pub colour: [f32; 3],
    pub pattern_offset: [f32; 3],
    pub lean: [f32; 2],
    pub hero: bool,
}

/// Rejection and count diagnostics per species.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SpeciesStats {
    pub requested: u32,
    pub placed: u32,
    pub heroes: u32,
    pub rejected_water: u64,
    pub rejected_path: u64,
    pub rejected_height: u64,
    pub rejected_tree_line: u64,
    pub rejected_slope: u64,
    pub rejected_wetness: u64,
    pub rejected_mask: u64,
    pub rejected_spacing: u64,
    pub rejected_probability: u64,
}

/// Whole-forest growing result.
#[derive(Debug, Clone)]
pub struct GrowResult {
    pub placements: BTreeMap<String, Vec<Placement>>,
    pub stats: BTreeMap<String, SpeciesStats>,
}

impl GrowResult {
    /// Converts one species' placements into a RENDOM binary/JSON copy `Table` relative to `origin`.
    pub fn table_for(&self, species: &str, origin: Vec3) -> Result<Table, Error> {
        let items = self.placements.get(species).map(Vec::as_slice).unwrap_or(&[]);
        placements_to_table(items, origin)
    }

    /// Total number of placed plants across all species.
    pub fn total_placed(&self) -> usize {
        self.placements.values().map(Vec::len).sum()
    }
}

/// Builds a `Build::Copies`-ready `Table` from placements relative to object `origin`.
pub fn placements_to_table(items: &[Placement], origin: Vec3) -> Result<Table, Error> {
    let n = items.len();
    let mut ids = Vec::with_capacity(n);
    let mut places = Vec::with_capacity(n);
    let mut turns = Vec::with_capacity(n);
    let mut scales = Vec::with_capacity(n);
    let mut variants = Vec::with_capacity(n);
    let mut seeds = Vec::with_capacity(n);
    let mut colours = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n);

    for item in items {
        ids.push(item.id);
        places.push([
            item.place[0] - origin[0],
            item.place[1] - origin[1],
            item.place[2] - origin[2],
        ]);
        turns.push(item.turn);
        scales.push(item.scale);
        variants.push(item.variant);
        seeds.push(item.seed);
        colours.push(item.colour);
        offsets.push(item.pattern_offset);
    }

    let table = Table::default()
        .with("id", Column::U32(ids))
        .with("rest_place", Column::Vec3(places))
        .with("rest_turn", Column::Turn(turns))
        .with("scale", Column::F32(scales))
        .with("variant", Column::U32(variants))
        .with("seed", Column::U32(seeds))
        .with("colour", Column::Vec3(colours))
        .with("pattern_offset", Column::Vec3(offsets));
    Ok(table)
}

/// Spatial hash grid for O(1) neighbour spacing and nursery queries.
struct SpatialGrid {
    cell: f32,
    buckets: HashMap<(i32, i32), Vec<(f32, f32, f32, u32)>>,
}

impl SpatialGrid {
    fn new(cell: f32) -> Self {
        Self {
            cell: cell.max(0.25),
            buckets: HashMap::new(),
        }
    }

    fn key(&self, x: f32, y: f32) -> (i32, i32) {
        ((x / self.cell).floor() as i32, (y / self.cell).floor() as i32)
    }

    fn insert(&mut self, x: f32, y: f32, radius: f32, species_idx: u32) {
        self.buckets
            .entry(self.key(x, y))
            .or_default()
            .push((x, y, radius, species_idx));
    }

    /// True if any existing entry lies closer than `max(radius, entry_radius)`.
    fn too_close(&self, x: f32, y: f32, radius: f32, max_other_radius: f32) -> bool {
        let search = radius.max(max_other_radius);
        let span = (search / self.cell).ceil() as i32;
        let (cx, cy) = self.key(x, y);
        for dy in -span..=span {
            for dx in -span..=span {
                if let Some(list) = self.buckets.get(&(cx + dx, cy + dy)) {
                    for &(px, py, pr, _) in list {
                        let req = radius.max(pr);
                        let ddx = x - px;
                        let ddy = y - py;
                        if ddx * ddx + ddy * ddy < req * req {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Counts entries within `radius` (optionally restricted to a list of species indices).
    fn count_within(&self, x: f32, y: f32, radius: f32, filter: Option<&[u32]>) -> u32 {
        let span = (radius / self.cell).ceil() as i32;
        let (cx, cy) = self.key(x, y);
        let r2 = radius * radius;
        let mut count = 0u32;
        for dy in -span..=span {
            for dx in -span..=span {
                if let Some(list) = self.buckets.get(&(cx + dx, cy + dy)) {
                    for &(px, py, _, sp) in list {
                        if let Some(allowed) = filter
                            && !allowed.contains(&sp)
                        {
                            continue;
                        }
                        let ddx = x - px;
                        let ddy = y - py;
                        if ddx * ddx + ddy * ddy <= r2 {
                            count += 1;
                        }
                    }
                }
            }
        }
        count
    }
}

/// Evaluates ecological growing rules + composition overrides on `field`.
pub fn grow(field: &HeightField, spec: &GrowSpec) -> Result<GrowResult, Error> {
    field.validate()?;
    if spec.species.is_empty() {
        return Err(refused(
            "grow.no_species",
            "grow spec lists no species".into(),
            "add at least one entry under \"species\"",
        ));
    }

    let global_bounds = spec.bounds.unwrap_or(field.bounds);
    let sun_rad = spec.sun_azimuth_deg.to_radians();
    // Sun vector in XY (azimuth 0 = +Y north, 90 = +X east, 180 = -Y south).
    let sun_xy = [sun_rad.sin(), sun_rad.cos()];

    let mut placements: BTreeMap<String, Vec<Placement>> = BTreeMap::new();
    let mut stats: BTreeMap<String, SpeciesStats> = BTreeMap::new();
    let mut species_index: BTreeMap<String, u32> = BTreeMap::new();
    for (idx, sp) in spec.species.iter().enumerate() {
        placements.insert(sp.name.clone(), Vec::new());
        stats.insert(
            sp.name.clone(),
            SpeciesStats {
                requested: sp.count,
                ..SpeciesStats::default()
            },
        );
        species_index.insert(sp.name.clone(), idx as u32);
    }

    let max_canopy_spacing = spec
        .species
        .iter()
        .filter(|s| s.layer == PlantLayer::Canopy)
        .map(|s| s.min_spacing_m)
        .fold(4.0f32, f32::max);
    let max_under_spacing = spec
        .species
        .iter()
        .filter(|s| s.layer == PlantLayer::Understory)
        .map(|s| s.min_spacing_m)
        .fold(1.0f32, f32::max);
    let max_ground_spacing = spec
        .species
        .iter()
        .filter(|s| s.layer == PlantLayer::Ground)
        .map(|s| s.min_spacing_m)
        .fold(0.5f32, f32::max);

    let mut canopy_grid = SpatialGrid::new(max_canopy_spacing.max(4.0));
    let mut under_grid = SpatialGrid::new(max_under_spacing.max(1.5));
    let mut ground_grid = SpatialGrid::new(max_ground_spacing.max(1.0));
    let mut max_hero_clear = max_canopy_spacing;

    // 1. Place hand-placed hero plants FIRST so composition always wins and procedural
    //    neighbours naturally part around them.
    for (hi, hero) in spec.heroes.iter().enumerate() {
        let Some(&sp_idx) = species_index.get(&hero.species) else {
            return Err(refused(
                "grow.unknown_species",
                format!("hero plant refers to unknown species \"{}\"", hero.species),
                "match hero.species to an entry in spec.species",
            ));
        };
        let rule = &spec.species[sp_idx as usize];
        let [x, y] = hero.at;
        let z = field.sample_height(x, y);
        if !hero.force {
            if is_in_water(x, y, z, spec) || is_on_path(x, y, spec) {
                continue;
            }
        }
        let (normal, _) = field.sample_normal_and_slope(x, y);
        let turn = plant_turn(hero.yaw_deg.to_radians(), normal, rule.align_to_slope);
        let list = placements.get_mut(&hero.species).unwrap();
        let id = list.len() as u32;
        let seed = mix_u32(spec.seed ^ 0x51A7_0001, (sp_idx << 20) ^ hi as u32);
        list.push(Placement {
            id,
            place: [x, y, z - hero.sink_m],
            turn,
            scale: hero.scale.max(0.05),
            variant: hero.variant % rule.variants.max(1),
            seed,
            colour: [1.0, 1.0, 1.0],
            pattern_offset: [
                rand01(seed, 10) * 32.0,
                rand01(seed, 11) * 32.0,
                rand01(seed, 12) * 32.0,
            ],
            lean: hero.lean,
            hero: true,
        });
        let st = stats.get_mut(&hero.species).unwrap();
        st.placed += 1;
        st.heroes += 1;
        let clear = hero.clear_radius_m.max(rule.min_spacing_m);
        max_hero_clear = max_hero_clear.max(clear);
        match rule.layer {
            PlantLayer::Canopy => canopy_grid.insert(x, y, clear, sp_idx),
            PlantLayer::Understory => under_grid.insert(x, y, clear, sp_idx),
            PlantLayer::Ground => ground_grid.insert(x, y, clear, sp_idx),
        }
    }

    // 2. Process species in stratum order (Canopy -> Understory -> Ground), preserving spec order
    //    within each stratum so older/nurse species exist before young/understory species.
    let mut order: Vec<usize> = (0..spec.species.len()).collect();
    order.sort_by_key(|&i| match spec.species[i].layer {
        PlantLayer::Canopy => 0u8,
        PlantLayer::Understory => 1u8,
        PlantLayer::Ground => 2u8,
    });

    for sp_idx in order {
        let rule = &spec.species[sp_idx];
        if rule.count == 0 {
            continue;
        }
        let bounds = clamp_bounds(rule.bounds.unwrap_or(global_bounds), field.bounds);
        let bw = bounds[2] - bounds[0];
        let bh = bounds[3] - bounds[1];
        if bw <= 0.0 || bh <= 0.0 {
            continue;
        }

        let parent_ids: Option<Vec<u32>> = rule.nursery.as_ref().map(|n| {
            n.parent_species
                .iter()
                .filter_map(|name| species_index.get(name).copied())
                .collect()
        });

        let target = rule.count;
        // Cap attempts cleanly so impossible rules terminate rapidly with exact rejection stats.
        let max_attempts = (target as u64).saturating_mul(28).max(4096);
        let sp_seed = mix_u32(spec.seed, (sp_idx as u32 + 1).wrapping_mul(0x9E37_79B9));
        let st = stats.get_mut(&rule.name).unwrap();
        let list = placements.get_mut(&rule.name).unwrap();

        let mut placed_here = 0u32;
        for attempt in 0..max_attempts {
            if placed_here >= target {
                break;
            }
            let h = mix_u32(sp_seed, attempt as u32);
            let x = bounds[0] + rand01(h, 0) * bw;
            let y = bounds[1] + rand01(h, 1) * bh;
            let z = field.sample_height(x, y);

            // Hard rule 1: no plant in water or river channels.
            if is_in_water(x, y, z, spec) {
                st.rejected_water += 1;
                continue;
            }

            // Hard rule 2: paths kept open.
            if is_on_path(x, y, spec) {
                st.rejected_path += 1;
                continue;
            }

            // Hard rule 3: altitude band & alpine tree line.
            if z < rule.min_height_m || z > rule.max_height_m {
                st.rejected_height += 1;
                continue;
            }
            let mut treeline_prob = 1.0f32;
            let mut treeline_scale = 1.0f32;
            if rule.layer == PlantLayer::Canopy
                && let Some(tl) = spec.tree_line_m
            {
                if z > tl {
                    st.rejected_tree_line += 1;
                    continue;
                }
                let fade = spec.tree_line_fade_m.max(1.0);
                if z > tl - fade {
                    let frac = ((tl - z) / fade).clamp(0.0, 1.0);
                    treeline_prob = frac * frac * (3.0 - 2.0 * frac);
                    treeline_scale = 1.0 - rule.tree_line_stunt.clamp(0.0, 0.85) * (1.0 - frac);
                }
            }

            // Hard rule 4: steepness / slope.
            let (normal, slope_deg) = field.sample_normal_and_slope(x, y);
            if slope_deg < rule.min_slope_deg || slope_deg > rule.max_slope_deg {
                st.rejected_slope += 1;
                continue;
            }

            // Rule 5: wetness & hollows.
            let wetness = field.sample_wetness(x, y);
            if wetness < rule.min_wetness || wetness > rule.max_wetness {
                st.rejected_wetness += 1;
                continue;
            }

            // Rule 6: composition overrides (hard Clear + painted mask + soft Suppress/Boost).
            let mut comp_mult = 1.0f32;
            let mut cleared = false;
            let mask_val = field.sample_compose_mask(x, y);
            if mask_val < 0.05 {
                cleared = true;
            } else if mask_val < 0.5 {
                comp_mult *= mask_val * 2.0;
            } else if mask_val > 0.5 {
                comp_mult *= 1.0 + (mask_val - 0.5) * 4.0;
            }
            for zone in &spec.overrides {
                if !zone.applies_to(&rule.name) {
                    continue;
                }
                let w = zone.weight(x, y) * zone.strength.clamp(0.0, 1.0);
                if w <= 0.0 {
                    continue;
                }
                match zone.kind {
                    MaskKind::Clear => {
                        if w >= 0.99 {
                            cleared = true;
                            break;
                        }
                        comp_mult *= 1.0 - w;
                    }
                    MaskKind::Suppress => comp_mult *= 1.0 - w,
                    MaskKind::Boost => comp_mult *= 1.0 + w * 3.0,
                }
            }
            if cleared || comp_mult <= 0.001 {
                st.rejected_mask += 1;
                continue;
            }

            // Rule 7: side of the sun (aspect) + wetness preference + nursery (young around old).
            let mut prob = treeline_prob * comp_mult;
            if rule.sun_strength > 0.0 {
                let horiz_len = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
                let aspect_dot = if horiz_len > 1e-4 {
                    (normal[0] * sun_xy[0] + normal[1] * sun_xy[1]) / horiz_len
                } else {
                    0.0
                };
                // Alignment in [0, 1] between terrain aspect and desired sun preference.
                let align = 0.5 + 0.5 * aspect_dot * rule.sun_preference.clamp(-1.0, 1.0);
                let factor = (1.0 - rule.sun_strength.clamp(0.0, 1.0)) + rule.sun_strength * align;
                prob *= factor;
            }
            if let Some(pref_w) = rule.wetness_preference {
                let d = (wetness - pref_w).abs();
                prob *= (1.0 - d * 0.75).max(0.15);
            }
            let mut nursery_scale = 1.0f32;
            if let Some(nursery) = &rule.nursery {
                let filter_slice = parent_ids
                    .as_deref()
                    .filter(|ids| !ids.is_empty());
                let parents_near = canopy_grid.count_within(x, y, nursery.radius_m, filter_slice);
                if parents_near > 0 {
                    prob *= 1.0 + nursery.boost.max(0.0);
                    nursery_scale = nursery.young_scale_factor.clamp(0.25, 1.5);
                } else {
                    prob *= 0.25;
                }
            }
            // Normalize acceptance probability into [0, 1].
            let accept = prob.min(1.0);
            if rand01(h, 2) > accept {
                st.rejected_probability += 1;
                continue;
            }

            // Hard rule 8: minimum spacing to neighbours in the same stratum.
            let spacing = rule.min_spacing_m.max(0.0);
            if spacing > 0.0 {
                let too_close = match rule.layer {
                    PlantLayer::Canopy => canopy_grid.too_close(x, y, spacing, max_hero_clear),
                    PlantLayer::Understory => under_grid.too_close(x, y, spacing, max_under_spacing),
                    PlantLayer::Ground => ground_grid.too_close(x, y, spacing, max_ground_spacing),
                };
                if too_close {
                    st.rejected_spacing += 1;
                    continue;
                }
            }

            // Pick variant (dense interior stand prefers bare-lower-trunk variant if configured).
            let variants = rule.variants.max(1);
            let mut variant = (h.wrapping_mul(2654435761) >> 24) % variants;
            if let Some(dense_v) = rule.dense_variant
                && rule.layer == PlantLayer::Canopy
            {
                let neighbors = canopy_grid.count_within(x, y, (spacing * 2.5).max(8.0), None);
                if neighbors >= rule.dense_neighbors {
                    variant = dense_v % variants;
                }
            }

            let s0 = rule.scale_range[0].max(0.05);
            let s1 = rule.scale_range[1].max(s0);
            let base_scale = s0 + rand01(h, 3) * (s1 - s0);
            let scale = (base_scale * treeline_scale * nursery_scale).max(0.05);

            let yaw = rand01(h, 4) * std::f32::consts::TAU;
            let turn = plant_turn(yaw, normal, rule.align_to_slope);
            let lean = if rule.lean_on_slope > 0.0 {
                let slope_rad = slope_deg.to_radians();
                let mag = (slope_rad.sin() * rule.lean_on_slope).clamp(0.0, 0.45);
                let hl = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
                if hl > 1e-4 {
                    [normal[0] / hl * mag, normal[1] / hl * mag]
                } else {
                    [0.0, 0.0]
                }
            } else {
                [0.0, 0.0]
            };

            let jitter = |dim: u32, amp: f32| (1.0 + (rand01(h, dim) * 2.0 - 1.0) * amp).clamp(0.4, 1.5);
            let colour = [
                jitter(5, rule.colour_jitter[0]),
                jitter(6, rule.colour_jitter[1]),
                jitter(7, rule.colour_jitter[2]),
            ];
            let pattern_offset = [
                rand01(h, 8) * 32.0,
                rand01(h, 9) * 32.0,
                rand01(h, 10) * 32.0,
            ];

            let id = list.len() as u32;
            list.push(Placement {
                id,
                place: [x, y, z - rule.sink_m],
                turn,
                scale,
                variant,
                seed: h,
                colour,
                pattern_offset,
                lean,
                hero: false,
            });
            match rule.layer {
                PlantLayer::Canopy => canopy_grid.insert(x, y, spacing, sp_idx as u32),
                PlantLayer::Understory => under_grid.insert(x, y, spacing, sp_idx as u32),
                PlantLayer::Ground => ground_grid.insert(x, y, spacing, sp_idx as u32),
            }
            placed_here += 1;
            st.placed += 1;
        }
    }

    // Shared spatial cell layout (48 m × 48 m cells, 2D Morton Z-order of (cx, cy), then variant)
    // so emitted `.rtab` copy tables arrive pre-sorted for GPU cell culling, LODs, shadows, and wind.
    for list in placements.values_mut() {
        list.sort_by_key(|p| {
            let cx = (p.place[0] / CELL_SIZE_M).floor() as i32;
            let cy = (p.place[1] / CELL_SIZE_M).floor() as i32;
            (morton_2d_signed(cx, cy), p.variant, p.id)
        });
        for (i, p) in list.iter_mut().enumerate() {
            p.id = i as u32;
        }
    }

    Ok(GrowResult { placements, stats })
}

/// Shared spatial cell size in metres for copy-table row ordering (48 m × 48 m cells).
pub const CELL_SIZE_M: f32 = 48.0;

/// Computes a 2D Morton (Z-order) code for signed cell coordinates `(cx, cy)`.
pub fn morton_2d_signed(cx: i32, cy: i32) -> u64 {
    // Bias signed coordinates by 2^30 into non-negative u32 while preserving spatial locality.
    let ux = (cx as i64 + (1i64 << 30)).clamp(0, u32::MAX as i64) as u32;
    let uy = (cy as i64 + (1i64 << 30)).clamp(0, u32::MAX as i64) as u32;
    part1_by1(ux) | (part1_by1(uy) << 1)
}

fn part1_by1(n: u32) -> u64 {
    let mut x = n as u64;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

fn is_in_water(x: f32, y: f32, z: f32, spec: &GrowSpec) -> bool {
    if let Some(wl) = spec.water_level_m
        && z <= wl
    {
        return true;
    }
    spec.rivers.iter().any(|r| r.excludes(x, y))
}

fn is_on_path(x: f32, y: f32, spec: &GrowSpec) -> bool {
    spec.paths.iter().any(|p| p.excludes(x, y))
}

fn clamp_bounds(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}

fn point_segment_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-12 {
        return ((p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2)).sqrt();
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2).clamp(0.0, 1.0);
    let qx = a[0] + abx * t;
    let qy = a[1] + aby * t;
    ((p[0] - qx).powi(2) + (p[1] - qy).powi(2)).sqrt()
}

/// Builds a unit quaternion rotating `+Z` partially toward `normal` (`align` in `[0, 1]`) and yawing around `Z`.
fn plant_turn(yaw_rad: f32, normal: Vec3, align: f32) -> Turn {
    let hz = (0.5 * yaw_rad).sin();
    let hw = (0.5 * yaw_rad).cos();
    let q_yaw = [0.0, 0.0, hz, hw];
    let a = align.clamp(0.0, 1.0);
    if a <= 1e-4 {
        return q_yaw;
    }
    // Interpolate up vector [0, 0, 1] -> normal.
    let up = normalize([normal[0] * a, normal[1] * a, 1.0 + (normal[2] - 1.0) * a]);
    let dot_z = up[2].clamp(-1.0, 1.0);
    if dot_z > 0.9999 {
        return q_yaw;
    }
    // Shortest-arc quaternion from [0, 0, 1] to `up`: axis = [0,0,1] x up = [-up.y, up.x, 0].
    let ax = -up[1];
    let ay = up[0];
    let al = (ax * ax + ay * ay).sqrt();
    if al <= 1e-6 {
        return q_yaw;
    }
    let half = 0.5 * dot_z.acos();
    let s = half.sin() / al;
    let q_tilt = [ax * s, ay * s, 0.0, half.cos()];
    quat_mul(q_tilt, q_yaw)
}

fn quat_mul(a: Turn, b: Turn) -> Turn {
    let q = [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ];
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-8 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn mix_u32(a: u32, b: u32) -> u32 {
    let mut x = a ^ b.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

fn rand01(seed: u32, dim: u32) -> f32 {
    random::unit(random::of_element(seed, dim))
}

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

fn default_schema() -> String {
    "rendom.grow/1".into()
}
fn default_one() -> f32 {
    1.0
}
fn default_two() -> f32 {
    2.0
}
fn default_true() -> bool {
    true
}
fn default_u32_one() -> u32 {
    1
}
fn default_neg_inf() -> f32 {
    -1.0e9
}
fn default_pos_inf() -> f32 {
    1.0e9
}
fn default_max_slope() -> f32 {
    38.0
}
fn default_spacing() -> f32 {
    3.5
}
fn default_scale_range() -> [f32; 2] {
    [0.8, 1.25]
}
fn default_stunt() -> f32 {
    0.5
}
fn default_sink() -> f32 {
    0.15
}
fn default_dense_neighbors() -> u32 {
    4
}
fn default_colour_jitter() -> [f32; 3] {
    [0.06, 0.06, 0.04]
}
fn default_sun_azimuth() -> f32 {
    180.0
}
fn default_treeline_fade() -> f32 {
    120.0
}
fn default_hero_clear() -> f32 {
    4.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_mountain_field() -> HeightField {
        // 100x100 grid over [-500, -500]..[500, 500], sloping up from Y=-500 (z=1400m) to Y=+500 (z=2600m)
        // with a steep cliff on X > 300 (> 45 deg) and a lake depression below z = 1480m near Y=-450.
        let w = 101u32;
        let h = 101u32;
        let mut heights = vec![0.0f32; (w * h) as usize];
        for row in 0..h {
            let y = 500.0 - (row as f32 / (h - 1) as f32) * 1000.0;
            for col in 0..w {
                let x = -500.0 + (col as f32 / (w - 1) as f32) * 1000.0;
                // Base slope rising north (+Y): 1400..2600 m (~50 deg? No, 1200/1000 = 1.2 -> 50 deg; let's make gentle 1500..2350 -> 40 deg? Let's make 1450..2250m = 0.8 slope? Still 38.6 deg! Let's make 1450..1850m (~21.8 deg) + alpine peak >2250 near y>250).
                let mut z = 1450.0 + ((y + 500.0) / 1000.0) * 400.0;
                if y > 250.0 {
                    z += (y - 250.0) * 1.4; // climbs to 2200+ m -> crosses tree line at 2000m
                }
                if x > 280.0 {
                    // Steep cliff > 55 deg on east edge
                    z += (x - 280.0) * 1.6;
                }
                heights[(row * w + col) as usize] = z;
            }
        }
        HeightField {
            width: w,
            height: h,
            bounds: [-500.0, -500.0, 500.0, 500.0],
            heights,
            wetness: None,
            wind: None,
            compose_mask: None,
        }
    }

    fn base_species(name: &str, count: u32, spacing: f32) -> SpeciesRule {
        SpeciesRule {
            name: name.into(),
            layer: PlantLayer::Canopy,
            variants: 3,
            count,
            min_height_m: 1400.0,
            max_height_m: 2500.0,
            min_slope_deg: 0.0,
            max_slope_deg: 35.0,
            sun_preference: 0.0,
            sun_strength: 0.0,
            min_wetness: 0.0,
            max_wetness: 1.0,
            wetness_preference: None,
            min_spacing_m: spacing,
            scale_range: [0.8, 1.2],
            tree_line_stunt: 0.5,
            sink_m: 0.1,
            lean_on_slope: 0.2,
            align_to_slope: 0.0,
            nursery: None,
            dense_variant: None,
            dense_neighbors: 4,
            colour_jitter: [0.05, 0.05, 0.03],
            bounds: None,
        }
    }

    #[test]
    fn same_seed_gives_identical_forest() {
        let field = test_mountain_field();
        let spec = GrowSpec {
            schema: "rendom.grow/1".into(),
            seed: 42,
            bounds: None,
            sun_azimuth_deg: 180.0,
            water_level_m: Some(1500.0),
            tree_line_m: Some(1950.0),
            tree_line_fade_m: 100.0,
            rivers: vec![PolylineZone {
                name: "akkem".into(),
                points: vec![[0.0, -500.0], [0.0, 500.0]],
                half_width_m: 25.0,
                margin_m: 5.0,
            }],
            paths: vec![PolylineZone {
                name: "trail".into(),
                points: vec![[-400.0, -100.0], [200.0, -100.0]],
                half_width_m: 4.0,
                margin_m: 2.0,
            }],
            overrides: vec![],
            heroes: vec![],
            species: vec![base_species("larch", 400, 6.0)],
        };

        let a = grow(&field, &spec).unwrap();
        let b = grow(&field, &spec).unwrap();
        assert_eq!(a.placements["larch"], b.placements["larch"]);
        assert!(a.placements["larch"].len() > 100);

        let mut other = spec.clone();
        other.seed = 43;
        let c = grow(&field, &other).unwrap();
        assert_ne!(a.placements["larch"], c.placements["larch"]);
    }

    #[test]
    fn enforces_tree_line_slope_distance_water_and_paths() {
        let field = test_mountain_field();
        let water_level = 1520.0;
        let tree_line = 1950.0;
        let max_slope = 35.0;
        let spacing = 8.0;
        let river = PolylineZone {
            name: "river".into(),
            points: vec![[-100.0, -500.0], [-80.0, 500.0]],
            half_width_m: 22.0,
            margin_m: 6.0,
        };
        let path = PolylineZone {
            name: "trail".into(),
            points: vec![[-450.0, 0.0], [250.0, 0.0]],
            half_width_m: 5.0,
            margin_m: 3.0,
        };
        let clearing = MaskZone {
            name: "glade".into(),
            kind: MaskKind::Clear,
            shape: ZoneShape::Circle {
                at: [100.0, -150.0],
                radius_m: 60.0,
                feather_m: 0.0,
            },
            strength: 1.0,
            species: vec![],
        };
        let hero = HeroPlant {
            species: "larch".into(),
            at: [100.0, -150.0], // inside the clearing — composition overrules!
            variant: 2,
            scale: 1.45,
            yaw_deg: 30.0,
            lean: [0.0, 0.0],
            sink_m: 0.1,
            clear_radius_m: 12.0,
            force: true,
        };

        let spec = GrowSpec {
            schema: "rendom.grow/1".into(),
            seed: 7,
            bounds: None,
            sun_azimuth_deg: 180.0,
            water_level_m: Some(water_level),
            tree_line_m: Some(tree_line),
            tree_line_fade_m: 80.0,
            rivers: vec![river.clone()],
            paths: vec![path.clone()],
            overrides: vec![clearing.clone()],
            heroes: vec![hero],
            species: vec![base_species("larch", 600, spacing)],
        };

        let res = grow(&field, &spec).unwrap();
        let trees = &res.placements["larch"];
        assert!(trees.len() > 150, "expected plenty of trees, got {}", trees.len());

        // Hero placed inside the clearing despite clearing mask (anywhere in Morton-sorted output).
        let hero_placed = trees.iter().find(|t| t.hero).expect("missing hero tree");
        assert!((hero_placed.place[0] - 100.0).abs() < 1e-4);
        assert!((hero_placed.place[1] + 150.0).abs() < 1e-4);

        for (i, t) in trees.iter().enumerate() {
            let x = t.place[0];
            let y = t.place[1];
            let z = field.sample_height(x, y);
            if !t.hero {
                assert!(z > water_level, "tree {i} in water: z={z}");
                assert!(z <= tree_line, "tree {i} above tree line: z={z}");
                let (_, slope) = field.sample_normal_and_slope(x, y);
                assert!(slope <= max_slope + 1e-3, "tree {i} on steep slope: {slope}");
                assert!(!river.excludes(x, y), "tree {i} inside river at ({x},{y})");
                assert!(!path.excludes(x, y), "tree {i} on path at ({x},{y})");
                let d_glade = ((x - 100.0).powi(2) + (y + 150.0).powi(2)).sqrt();
                assert!(d_glade >= 60.0, "non-hero tree {i} inside clearing: d={d_glade}");
            }
            for other in &trees[i + 1..] {
                let d = ((x - other.place[0]).powi(2) + (y - other.place[1]).powi(2)).sqrt();
                let req = if t.hero || other.hero { 12.0 } else { spacing };
                assert!(d + 1e-3 >= req, "trees too close: d={d} < {req}");
            }
        }
    }
}
