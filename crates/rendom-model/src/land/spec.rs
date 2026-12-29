//! Declarative landscape specification (`rendom.land/1`).

use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Schema identifier for landscape files (`*.land.json`).
pub const LAND_SCHEMA: &str = "rendom.land/1";

fn default_schema() -> String {
    LAND_SCHEMA.to_owned()
}
fn default_seed() -> u32 {
    42
}
fn default_size() -> [f32; 2] {
    [400.0, 400.0]
}
fn default_grid() -> u32 {
    512
}
fn default_wind() -> f32 {
    25.0
}
fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}

/// Complete procedural landscape specification loaded from `*.land.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LandSpec {
    #[serde(default = "default_schema")]
    pub schema: String,
    #[serde(default = "default_seed")]
    pub seed: u32,
    /// Full `[width_x, depth_y]` extent in metres (100 m to 40,000 m+).
    #[serde(default = "default_size")]
    pub size: [f32; 2],
    /// World `[x, y]` centre of the landscape in metres.
    #[serde(default)]
    pub origin: [f32; 2],
    /// Macro heightfield grid resolution per side (`64..=4096`, default `512`).
    #[serde(default = "default_grid")]
    pub grid: u32,
    /// Optional high-detail near heightfield grid resolution for large (`> 1 km`) worlds.
    #[serde(default)]
    pub detail_grid: Option<u32>,
    /// Prevailing wind direction in degrees (0 = +X, 90 = +Y).
    #[serde(default = "default_wind")]
    pub wind_degrees: f32,
    /// Camera or hero focus zones where mesh density and texture detail concentrate.
    #[serde(default)]
    pub focus: Vec<FocusZone>,
    /// Adaptive restricted-quadtree LOD parameters.
    #[serde(default)]
    pub lod: LodConfig,
    /// Concentric material/texture rings (innermost ring gets finest UVs and micro-ripples).
    #[serde(default)]
    pub rings: Vec<RingConfig>,
    /// Ordered stack of heightfield layers.
    #[serde(default)]
    pub layers: Vec<LayerSpec>,
    /// Surface shading and texture baking settings.
    #[serde(default)]
    pub material: MaterialSpec,
    /// Optional mask-driven clumped scatter tables (`Build::Copies`).
    #[serde(default)]
    pub scatter: Vec<ScatterSpec>,
}

/// Focus region (e.g. camera position, hero yard, or flight waypoint) attracting finer triangles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FocusZone {
    pub at: [f32; 2],
    #[serde(default = "default_focus_radius")]
    pub radius: f32,
    /// Target finest cell size in metres inside this focus zone.
    #[serde(default = "default_focus_cell")]
    pub cell: f32,
}

fn default_focus_radius() -> f32 {
    80.0
}
fn default_focus_cell() -> f32 {
    1.0
}

/// Restricted quadtree adaptive tessellation settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LodConfig {
    /// Minimum quad edge length in metres (finest allowed detail).
    #[serde(default = "default_min_cell")]
    pub min_cell: f32,
    /// Maximum quad edge length in metres (coarsest far terrain).
    #[serde(default = "default_max_cell")]
    pub max_cell: f32,
    /// Cells per leaf tile side (even integer `4..=64`, default `16`).
    #[serde(default = "default_tile_cells")]
    pub tile_cells: u32,
    /// Curvature / ridge height-deviation threshold in metres that forces tile subdivision.
    #[serde(default = "default_ridge_threshold")]
    pub ridge_threshold: f32,
    /// Soft cap on output triangles (prevents accidental runaway subdivision).
    #[serde(default = "default_max_triangles")]
    pub max_triangles: u32,
    /// Distance falloff ratio: target cell size grows roughly as `distance * distance_ratio`.
    #[serde(default = "default_distance_ratio")]
    pub distance_ratio: f32,
}

fn default_min_cell() -> f32 {
    1.0
}
fn default_max_cell() -> f32 {
    80.0
}
fn default_tile_cells() -> u32 {
    16
}
fn default_ridge_threshold() -> f32 {
    0.45
}
fn default_max_triangles() -> u32 {
    500_000
}
fn default_distance_ratio() -> f32 {
    0.012
}

impl Default for LodConfig {
    fn default() -> Self {
        Self {
            min_cell: default_min_cell(),
            max_cell: default_max_cell(),
            tile_cells: default_tile_cells(),
            ridge_threshold: default_ridge_threshold(),
            max_triangles: default_max_triangles(),
            distance_ratio: default_distance_ratio(),
        }
    }
}

/// One concentric texture/material ring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RingConfig {
    pub name: String,
    /// Half-width radius around the primary focus (or origin) covered by this ring in metres.
    pub radius: f32,
    /// Square texture resolution for this ring's albedo, normal, roughness and AO maps.
    #[serde(default = "default_ring_tex")]
    pub texture_size: u32,
    /// Optional per-ring micro-ripple wavelength override in metres (`0` inherits material).
    #[serde(default)]
    pub ripple_wavelength: Option<f32>,
    /// Optional per-ring micro-ripple normal strength override (`0` disables on far rings).
    #[serde(default)]
    pub ripple_strength: Option<f32>,
}

fn default_ring_tex() -> u32 {
    1024
}

/// How a layer combines with the current heightfield.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Add,
    Sub,
    Mul,
    Max,
    Min,
    Replace,
}

/// Built-in geological base landforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaseForm {
    Plain,
    Hills,
    Ridge,
    Massif,
    Dunes,
    Canyon,
    Coast,
}

/// Dune morphology style for `BaseForm::Dunes`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuneStyle {
    #[default]
    Mixed,
    Barchan,
    Linear,
    Star,
}

/// Noise family for `LayerSpec::Noise`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseMode {
    #[default]
    Fbm,
    Ridged,
    Billow,
}

/// Gravity field mode for `LayerSpec::Gravity`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GravityMode {
    #[default]
    Vertical,
    Tilted,
    RadialIn,
    RadialOut,
    UpwardBend,
}

/// Aeolian wind-sculpting mode for `LayerSpec::Aeolian`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AeolianMode {
    StarDunes,
    #[default]
    Yardangs,
    StoneWaves,
}

/// Additive growth morphogenesis family for `LayerSpec::Growth`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrowthKind {
    DlaRidges,
    #[default]
    ReactionDiffusion,
    Spiral,
    Crystals,
}

/// Composition zone mask mode for `LayerSpec::ComposeMask`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComposeMaskKind {
    #[default]
    Calm,
    Detail,
    Mass,
}

/// True 3D overhanging solid formation baked via `rendom-form` dual contouring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverhangKind {
    #[default]
    Arch,
    Hoodoo,
    FloatingIslands,
    RingWorld,
}

/// One drawn 3D crest polyline (`[x, y, height_m]`) for [`LayerSpec::Ridges`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RidgeCrest {
    /// Control points along the crest `[x, y, height_m]` in world metres (at least 2 points).
    pub points: Vec<[f32; 3]>,
    /// Optional per-crest upper flank slope in degrees (overrides layer `slope_degrees`).
    #[serde(default)]
    pub slope_degrees: Option<f32>,
    /// Optional per-crest concavity exponent (`> 1.0`, overrides layer `concavity`).
    #[serde(default)]
    pub concavity: Option<f32>,
    /// Optional per-crest lateral reach in metres (defaults to auto-computed from height & slope).
    #[serde(default)]
    pub width: Option<f32>,
    /// Optional per-crest branching side-spur strength (`0..1`, overrides layer `spur_strength`).
    #[serde(default)]
    pub spur_strength: Option<f32>,
    /// Optional crest sharpness (`0..1`, overrides layer `sharpness`).
    #[serde(default)]
    pub sharpness: Option<f32>,
    /// Optional uneven peaks & saddles between drawn control points (`0..0.6`, overrides layer `skyline_relief`).
    #[serde(default)]
    pub skyline_relief: Option<f32>,
}

/// Optional drawn river / valley floor centreline for [`LayerSpec::Ridges`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RidgeRiver {
    /// River centreline `[x, y]` points in world metres (at least 2 points).
    pub points: Vec<[f32; 2]>,
    /// River water/bank elevation in metres (default `0.0`).
    #[serde(default)]
    pub height: f32,
    /// River width at the start of the polyline in metres (default `25.0`).
    #[serde(default = "default_river_width")]
    pub width: f32,
    /// Optional river width at the far end of the polyline in metres (linearly tapered from `width`).
    #[serde(default)]
    pub far_width: Option<f32>,
    /// Channel carve depth below `height` in metres (default `2.5`).
    #[serde(default = "default_river_depth")]
    pub depth: f32,
    /// Bank transition width in metres where ridge flanks sweep down to the water (default `35.0`).
    #[serde(default = "default_river_bank")]
    pub bank: f32,
}

/// One procedural or data-driven layer in the heightfield stack.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LayerSpec {
    /// Geological base landform (`plain`, `hills`, `ridge`, `massif`, `dunes`, `canyon`, `coast`).
    Base {
        form: BaseForm,
        #[serde(default = "default_base_height")]
        height: f32,
        #[serde(default = "default_base_scale")]
        wavelength: f32,
        #[serde(default)]
        at: [f32; 2],
        #[serde(default)]
        radius: Option<f32>,
        #[serde(default)]
        angle_degrees: f32,
        #[serde(default)]
        wind_degrees: Option<f32>,
        #[serde(default = "default_slip_degrees")]
        slip_degrees: f32,
        #[serde(default)]
        style: DuneStyle,
        #[serde(default = "default_sharpness")]
        sharpness: f32,
        #[serde(default = "default_peaks")]
        peaks: u32,
        #[serde(default)]
        width: Option<f32>,
        #[serde(default)]
        sea_level: f32,
        #[serde(default)]
        blend: BlendMode,
        #[serde(default)]
        seed_offset: u32,
    },
    /// Multi-octave noise with optional domain warping and spatial/elevation gating.
    Noise {
        #[serde(default)]
        mode: NoiseMode,
        #[serde(default = "default_octaves")]
        octaves: u32,
        #[serde(default = "default_noise_scale")]
        scale: f32,
        #[serde(default = "default_noise_amp")]
        amplitude: f32,
        #[serde(default = "default_persistence")]
        persistence: f32,
        #[serde(default = "default_lacunarity")]
        lacunarity: f32,
        #[serde(default)]
        warp_strength: f32,
        #[serde(default = "default_warp_scale")]
        warp_scale: f32,
        #[serde(default)]
        blend: BlendMode,
        #[serde(default)]
        at: Option<[f32; 2]>,
        #[serde(default)]
        radius: Option<f32>,
        #[serde(default)]
        min_height: Option<f32>,
        #[serde(default)]
        max_height: Option<f32>,
        #[serde(default)]
        seed_offset: u32,
    },
    /// Stepped geological or agricultural terraces.
    Terraces {
        #[serde(default = "default_step_height")]
        step_height: f32,
        #[serde(default = "default_terrace_sharp")]
        sharpness: f32,
        #[serde(default)]
        warp: f32,
        #[serde(default)]
        min_slope_degrees: f32,
        #[serde(default)]
        min_height: Option<f32>,
        #[serde(default)]
        max_height: Option<f32>,
    },
    /// Hydraulic (shallow-water pipe model) + thermal (talus angle) erosion.
    Erosion {
        #[serde(default = "default_erosion_iters")]
        iterations: u32,
        #[serde(default = "default_rain")]
        rain: f32,
        #[serde(default = "default_evap")]
        evaporation: f32,
        #[serde(default = "default_capacity")]
        capacity: f32,
        #[serde(default = "default_dissolve")]
        dissolve: f32,
        #[serde(default = "default_deposit")]
        deposit: f32,
        #[serde(default = "default_talus")]
        talus_degrees: f32,
        #[serde(default = "default_thermal_iters")]
        thermal_iterations: u32,
        #[serde(default = "default_thermal_rate")]
        thermal_rate: f32,
        #[serde(default = "default_true")]
        gpu: bool,
    },
    /// Free Slang height function (`float NAME(float2 place, float height)`).
    Slang {
        file: String,
        #[serde(default = "default_slang_fn")]
        function: String,
        #[serde(default)]
        blend: BlendMode,
        #[serde(default = "default_one")]
        amplitude: f32,
        #[serde(default)]
        offset: f32,
    },
    /// 16-bit (or 8-bit) PNG height picture mapped into world space.
    Heightmap {
        file: String,
        #[serde(default)]
        min_height: f32,
        #[serde(default = "default_hm_max")]
        max_height: f32,
        #[serde(default)]
        blend: BlendMode,
        /// Optional `[min_x, min_y, max_x, max_y]` placement in metres; defaults to full world.
        #[serde(default)]
        bounds: Option<[f32; 4]>,
    },
    /// Level pad where a yard, camp, or building stands ("level here, 40 x 30 m").
    Flatten {
        at: [f32; 2],
        size: [f32; 2],
        #[serde(default)]
        yaw: f32,
        /// Target elevation in metres; `None` samples the existing terrain at `at`.
        #[serde(default)]
        height: Option<f32>,
        #[serde(default = "default_falloff")]
        falloff: f32,
    },
    /// Road, trail, or carved riverbed along a polyline.
    Path {
        points: Vec<[f32; 2]>,
        #[serde(default = "default_path_width")]
        width: f32,
        #[serde(default = "default_path_falloff")]
        falloff: f32,
        /// Positive carves downward (river/trench), negative raises (causeway).
        #[serde(default)]
        depth: f32,
        /// Flatten cross-slope across the path width.
        #[serde(default = "default_true")]
        level: bool,
    },
    /// Procedural hexagonal basalt columns (terraced column field + optional bevelled hex prisms).
    Basalt {
        #[serde(default = "default_basalt_cell")]
        cell_size: f32,
        #[serde(default = "default_basalt_height")]
        height: f32,
        #[serde(default = "default_basalt_step")]
        step: f32,
        #[serde(default = "default_basalt_bevel")]
        bevel: f32,
        #[serde(default)]
        at: [f32; 2],
        #[serde(default = "default_basalt_radius")]
        radius: f32,
        #[serde(default = "default_basalt_falloff")]
        falloff: f32,
        /// Also emit crisp bevelled star-free hexagonal prism meshes for the hero columns.
        #[serde(default = "default_true")]
        add_columns: bool,
    },
    /// 3D normal-direction cliff rock displacement on steep slopes (> ~40 deg): strata ledges,
    /// vertical fracture cracks, and jutting rock faces impossible in a vertical-only heightfield.
    RockCliff {
        #[serde(default = "default_cliff_slope")]
        min_slope_degrees: f32,
        #[serde(default = "default_cliff_amp")]
        amplitude: f32,
        #[serde(default = "default_cliff_strata")]
        strata_scale: f32,
        #[serde(default = "default_cliff_crack")]
        crack_scale: f32,
        #[serde(default)]
        min_height: Option<f32>,
        #[serde(default)]
        seed_offset: u32,
        /// Architectural fracture step: breaks smooth curves into uneven-width flat vertical
        /// block facets, sharp bevelled vertical joints, and stepped horizontal ledges.
        #[serde(default)]
        fracture_joints: bool,
    },
    /// Stream-power tectonic uplift vs. fluvial river incision:
    /// leaf-vein branching valleys and sharp divides obeying optional skyline constraints.
    Uplift {
        #[serde(default = "default_uplift_iters")]
        iterations: u32,
        #[serde(default = "default_uplift_rate")]
        uplift: f32,
        #[serde(default = "default_uplift_k")]
        k_erode: f32,
        #[serde(default = "default_uplift_m")]
        area_exp: f32,
        #[serde(default = "default_one")]
        slope_exp: f32,
        #[serde(default = "default_uplift_diff")]
        diffusion: f32,
        #[serde(default = "default_uplift_talus")]
        talus_degrees: f32,
        #[serde(default = "default_one")]
        gravity_scale: f32,
        #[serde(default = "default_uplift_bias")]
        ridge_bias: f32,
        #[serde(default = "default_true")]
        keep_skyline: bool,
        #[serde(default)]
        seed_offset: u32,
    },
    /// Changed gravity field: scaled (0.33g soaring needles .. 3g slumped domes), sideways tilt,
    /// radial vortex pull, or smooth crack-free upward-bending world horizon.
    Gravity {
        #[serde(default = "default_one")]
        scale: f32,
        #[serde(default)]
        mode: GravityMode,
        #[serde(default)]
        direction_degrees: f32,
        #[serde(default = "default_grav_tilt")]
        tilt_degrees: f32,
        #[serde(default)]
        center: [f32; 2],
        #[serde(default = "default_grav_swirl")]
        swirl: f32,
        #[serde(default)]
        bend_curvature: f32,
        #[serde(default = "default_grav_iters")]
        iterations: u32,
        #[serde(default = "default_talus")]
        talus_degrees: f32,
        #[serde(default = "default_one")]
        strength: f32,
    },
    /// Directional sun / insolation weathering: sunlit faces slump into weathered scree while
    /// shaded faces keep sharp frost-locked crags, edges, and snowpack.
    SunWeather {
        #[serde(default = "default_sun_az")]
        sun_azimuth_degrees: f32,
        #[serde(default = "default_sun_el")]
        sun_elevation_degrees: f32,
        #[serde(default = "default_sun_iters")]
        iterations: u32,
        #[serde(default = "default_lit_talus")]
        lit_talus_degrees: f32,
        #[serde(default = "default_shade_talus")]
        shade_talus_degrees: f32,
        #[serde(default = "default_melt_depth")]
        melt_depth: f32,
        #[serde(default = "default_shade_crisp")]
        shade_crispness: f32,
    },
    /// Differential lithology: hard resistant caprock bands over soft erodible beds forming
    /// stepped mesas, benches, and fluted pedestals.
    Strata {
        #[serde(default = "default_strata_band")]
        band_height: f32,
        #[serde(default = "default_cap_ratio")]
        cap_ratio: f32,
        #[serde(default = "default_undercut")]
        undercut: f32,
        #[serde(default = "default_strata_warp")]
        warp: f32,
        #[serde(default = "default_strata_dip")]
        dip_xy: [f32; 2],
        #[serde(default = "default_strata_iters")]
        iterations: u32,
        #[serde(default)]
        seed_offset: u32,
    },
    /// Karst chemical dissolution: vertical limestone towers along fracture joints, doline
    /// sinkholes, and stepped mineral-rim travertine terrace pools.
    Karst {
        #[serde(default = "default_karst_spacing")]
        tower_spacing: f32,
        #[serde(default = "default_karst_height")]
        tower_height: f32,
        #[serde(default = "default_karst_diss")]
        dissolution: f32,
        #[serde(default = "default_karst_sinks")]
        sinkholes: u32,
        #[serde(default = "default_pool_step")]
        pool_step: f32,
        #[serde(default = "default_pool_level")]
        pool_level: f32,
        #[serde(default = "default_rim_height")]
        rim_height: f32,
        #[serde(default)]
        blend: BlendMode,
        #[serde(default)]
        seed_offset: u32,
    },
    /// Land sculpted directly from drawn 3D crest polylines (`[x, y, height_m]`) and an optional
    /// valley river line: concave slopes descend from every crest toward the river, with branching
    /// downhill side-ridges (spurs) and gullies running off each crest.
    Ridges {
        crests: Vec<RidgeCrest>,
        #[serde(default)]
        river: Option<RidgeRiver>,
        #[serde(default)]
        valley_height: f32,
        #[serde(default = "default_ridge_slope")]
        slope_degrees: f32,
        #[serde(default = "default_ridge_concavity")]
        concavity: f32,
        #[serde(default = "default_ridge_spurs")]
        spur_strength: f32,
        #[serde(default = "default_ridge_spur_spacing")]
        spur_spacing: f32,
        #[serde(default = "default_ridge_sharpness")]
        sharpness: f32,
        #[serde(default = "default_ridge_skyline_relief")]
        skyline_relief: f32,
        #[serde(default = "default_ridge_warp")]
        warp: f32,
        /// Radius in metres that rounds peaks, crests and ribs off; `0` leaves them as drawn.
        #[serde(default)]
        soften: f32,
        #[serde(default = "default_blend_replace")]
        blend: BlendMode,
        #[serde(default)]
        seed_offset: u32,
    },
    /// Glacial ice-flow erosion: parabolic U-valleys, amphitheatre cirques, and pyramidal horns.
    Glacier {
        #[serde(default = "default_glacier_iters")]
        iterations: u32,
        #[serde(default = "default_ice_depth")]
        ice_depth: f32,
        #[serde(default = "default_u_width")]
        u_width: f32,
        #[serde(default = "default_horn_sharp")]
        horn_sharpness: f32,
        #[serde(default = "default_glacier_snow")]
        snowline: f32,
    },
    /// Aeolian wind-sculpted forms: multi-wind star dunes, aerodynamic yardangs, and stone waves.
    Aeolian {
        #[serde(default)]
        mode: AeolianMode,
        #[serde(default)]
        wind_degrees: Option<f32>,
        #[serde(default = "default_sec_wind")]
        secondary_wind_degrees: f32,
        #[serde(default = "default_aeolian_height")]
        height: f32,
        #[serde(default = "default_aeolian_wl")]
        wavelength: f32,
        #[serde(default = "default_sharpness")]
        sharpness: f32,
        #[serde(default = "default_aeolian_iters")]
        iterations: u32,
        #[serde(default)]
        blend: BlendMode,
        #[serde(default)]
        seed_offset: u32,
    },
    /// Additive growth morphogenesis: dendritic ridges, reaction-diffusion
    /// plateaus, logarithmic shell spirals, and faceted crystal clusters.
    Growth {
        #[serde(default)]
        form: GrowthKind,
        #[serde(default = "default_growth_height")]
        height: f32,
        #[serde(default = "default_one")]
        scale: f32,
        #[serde(default = "default_growth_iters")]
        iterations: u32,
        #[serde(default = "default_rd_feed")]
        feed: f32,
        #[serde(default = "default_rd_kill")]
        kill: f32,
        #[serde(default = "default_rd_steps")]
        terrace_steps: u32,
        #[serde(default = "default_growth_arms")]
        arms: u32,
        #[serde(default)]
        at: [f32; 2],
        #[serde(default)]
        radius: Option<f32>,
        #[serde(default)]
        blend: BlendMode,
        #[serde(default)]
        seed_offset: u32,
    },
    /// Composition constraint: author-drawn 3D ridge/skyline polyline `[x, y, target_z]`
    /// kept within tight tolerance across subsequent uplift, erosion, and weathering.
    Skyline {
        points: Vec<[f32; 3]>,
        #[serde(default = "default_skyline_width")]
        width: f32,
        #[serde(default = "default_sharpness")]
        sharpness: f32,
        #[serde(default = "default_skyline_hold")]
        hold: f32,
        #[serde(default = "default_skyline_spurs")]
        spurs: f32,
        #[serde(default = "default_blend_max")]
        blend: BlendMode,
    },
    /// Composition zone mask: calm resting basin, focal detail boost, or compositional mass.
    ComposeMask {
        #[serde(default)]
        mode: ComposeMaskKind,
        at: [f32; 2],
        #[serde(default = "default_focus_radius")]
        radius: f32,
        #[serde(default = "default_compose_falloff")]
        falloff: f32,
        #[serde(default = "default_skyline_hold")]
        strength: f32,
        #[serde(default)]
        target_height: Option<f32>,
    },
    /// True 3D overhanging solid (arch, mushroom hoodoo, floating islands, ring world)
    /// baked ONCE via `rendom-form` dual contouring into closed bevelled static mesh geometry.
    Overhang {
        #[serde(default)]
        form: OverhangKind,
        #[serde(default)]
        at: [f32; 2],
        #[serde(default)]
        elevation: f32,
        #[serde(default = "default_overhang_scale")]
        scale: f32,
        #[serde(default = "default_overhang_count")]
        count: u32,
        #[serde(default)]
        yaw_degrees: f32,
        #[serde(default = "default_overhang_cell")]
        cell: f32,
        #[serde(default)]
        seed_offset: u32,
        /// Optional path to a rock/stone relief picture PNG used to bake de-lit albedo
        /// and high-frequency tangent-space normals onto the overhang surface.
        #[serde(default)]
        relief_picture: Option<String>,
        #[serde(default = "default_relief_strength")]
        relief_strength: f32,
    },
}

fn default_relief_strength() -> f32 {
    2.4
}
fn default_river_width() -> f32 {
    25.0
}
fn default_river_depth() -> f32 {
    2.5
}
fn default_river_bank() -> f32 {
    35.0
}
fn default_ridge_slope() -> f32 {
    38.0
}
fn default_ridge_concavity() -> f32 {
    2.1
}
fn default_ridge_spurs() -> f32 {
    0.65
}
fn default_ridge_spur_spacing() -> f32 {
    30.0
}
fn default_ridge_sharpness() -> f32 {
    0.98
}
fn default_ridge_skyline_relief() -> f32 {
    0.22
}
fn default_ridge_warp() -> f32 {
    5.0
}
fn default_blend_replace() -> BlendMode {
    BlendMode::Replace
}

fn default_base_height() -> f32 {
    30.0
}
fn default_base_scale() -> f32 {
    120.0
}
fn default_slip_degrees() -> f32 {
    33.0
}
fn default_sharpness() -> f32 {
    0.8
}
fn default_peaks() -> u32 {
    5
}
fn default_octaves() -> u32 {
    5
}
fn default_noise_scale() -> f32 {
    100.0
}
fn default_noise_amp() -> f32 {
    8.0
}
fn default_persistence() -> f32 {
    0.5
}
fn default_lacunarity() -> f32 {
    2.02
}
fn default_warp_scale() -> f32 {
    160.0
}
fn default_step_height() -> f32 {
    8.0
}
fn default_terrace_sharp() -> f32 {
    0.7
}
fn default_erosion_iters() -> u32 {
    80
}
fn default_rain() -> f32 {
    0.012
}
fn default_evap() -> f32 {
    0.018
}
fn default_capacity() -> f32 {
    4.0
}
fn default_dissolve() -> f32 {
    0.30
}
fn default_deposit() -> f32 {
    0.30
}
fn default_talus() -> f32 {
    36.0
}
fn default_thermal_iters() -> u32 {
    20
}
fn default_thermal_rate() -> f32 {
    0.35
}
fn default_slang_fn() -> String {
    "land_height".to_owned()
}
fn default_hm_max() -> f32 {
    100.0
}
fn default_falloff() -> f32 {
    10.0
}
fn default_path_width() -> f32 {
    4.0
}
fn default_path_falloff() -> f32 {
    4.0
}
fn default_basalt_cell() -> f32 {
    2.2
}
fn default_basalt_height() -> f32 {
    18.0
}
fn default_basalt_step() -> f32 {
    1.8
}
fn default_basalt_bevel() -> f32 {
    0.14
}
fn default_basalt_radius() -> f32 {
    75.0
}
fn default_basalt_falloff() -> f32 {
    25.0
}
fn default_cliff_slope() -> f32 {
    38.0
}
fn default_cliff_amp() -> f32 {
    24.0
}
fn default_cliff_strata() -> f32 {
    32.0
}
fn default_cliff_crack() -> f32 {
    45.0
}
fn default_uplift_iters() -> u32 {
    55
}
fn default_uplift_rate() -> f32 {
    0.55
}
fn default_uplift_k() -> f32 {
    0.0045
}
fn default_uplift_m() -> f32 {
    0.5
}
fn default_uplift_diff() -> f32 {
    0.07
}
fn default_uplift_talus() -> f32 {
    38.0
}
fn default_uplift_bias() -> f32 {
    0.40
}
fn default_grav_tilt() -> f32 {
    28.0
}
fn default_grav_swirl() -> f32 {
    0.45
}
fn default_grav_iters() -> u32 {
    42
}
fn default_sun_az() -> f32 {
    165.0
}
fn default_sun_el() -> f32 {
    28.0
}
fn default_sun_iters() -> u32 {
    35
}
fn default_lit_talus() -> f32 {
    24.0
}
fn default_shade_talus() -> f32 {
    64.0
}
fn default_melt_depth() -> f32 {
    0.55
}
fn default_shade_crisp() -> f32 {
    0.40
}
fn default_strata_band() -> f32 {
    14.0
}
fn default_cap_ratio() -> f32 {
    0.35
}
fn default_undercut() -> f32 {
    0.65
}
fn default_strata_warp() -> f32 {
    3.5
}
fn default_strata_dip() -> [f32; 2] {
    [0.035, -0.018]
}
fn default_strata_iters() -> u32 {
    24
}
fn default_karst_spacing() -> f32 {
    42.0
}
fn default_karst_height() -> f32 {
    58.0
}
fn default_karst_diss() -> f32 {
    0.72
}
fn default_karst_sinks() -> u32 {
    5
}
fn default_pool_step() -> f32 {
    1.6
}
fn default_pool_level() -> f32 {
    14.0
}
fn default_rim_height() -> f32 {
    0.45
}
fn default_glacier_iters() -> u32 {
    28
}
fn default_ice_depth() -> f32 {
    18.0
}
fn default_u_width() -> f32 {
    22.0
}
fn default_horn_sharp() -> f32 {
    0.65
}
fn default_glacier_snow() -> f32 {
    40.0
}
fn default_sec_wind() -> f32 {
    145.0
}
fn default_aeolian_height() -> f32 {
    24.0
}
fn default_aeolian_wl() -> f32 {
    55.0
}
fn default_aeolian_iters() -> u32 {
    16
}
fn default_growth_height() -> f32 {
    48.0
}
fn default_growth_iters() -> u32 {
    280
}
fn default_rd_feed() -> f32 {
    0.037
}
fn default_rd_kill() -> f32 {
    0.060
}
fn default_rd_steps() -> u32 {
    5
}
fn default_growth_arms() -> u32 {
    3
}
fn default_skyline_width() -> f32 {
    55.0
}
fn default_skyline_hold() -> f32 {
    0.92
}
fn default_skyline_spurs() -> f32 {
    0.35
}
fn default_blend_max() -> BlendMode {
    BlendMode::Max
}
fn default_compose_falloff() -> f32 {
    40.0
}
fn default_overhang_scale() -> f32 {
    30.0
}
fn default_overhang_count() -> u32 {
    1
}
fn default_overhang_cell() -> f32 {
    0.65
}

/// Built-in surface material colour/detail presets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialPreset {
    #[default]
    Dunes,
    Mountain,
    Canyon,
    Coast,
    Basalt,
    Meadow,
    Karst,
    Coral,
    Custom,
}

/// Surface texture baking parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialSpec {
    #[serde(default)]
    pub preset: MaterialPreset,
    #[serde(default)]
    pub colour_low: Option<[f32; 3]>,
    #[serde(default)]
    pub colour_high: Option<[f32; 3]>,
    #[serde(default)]
    pub colour_steep: Option<[f32; 3]>,
    #[serde(default)]
    pub colour_wet: Option<[f32; 3]>,
    #[serde(default)]
    pub colour_wind: Option<[f32; 3]>,
    #[serde(default)]
    pub roughness: Option<f32>,
    #[serde(default = "default_ao_strength")]
    pub ao_strength: f32,
    #[serde(default)]
    pub ripple_wavelength: Option<f32>,
    #[serde(default)]
    pub ripple_strength: Option<f32>,
    #[serde(default)]
    pub strata_scale: Option<f32>,
    #[serde(default)]
    pub strata_strength: Option<f32>,
    /// Snowline elevation (metres); above this gentle slopes receive snow.
    #[serde(default)]
    pub snow_line: Option<f32>,
    /// Optional tileable photo-like rock normal map PNG blended onto steep bare rock walls (>34 deg).
    #[serde(default)]
    pub rock_normal_file: Option<String>,
    /// Tile repeat size in metres for `rock_normal_file` (default 28.0 m).
    #[serde(default)]
    pub rock_normal_scale: Option<f32>,
    /// Strength of `rock_normal_file` blend on steep rock (0..2, default 0.85).
    #[serde(default)]
    pub rock_normal_strength: Option<f32>,
}

fn default_ao_strength() -> f32 {
    0.35
}

impl Default for MaterialSpec {
    fn default() -> Self {
        Self {
            preset: MaterialPreset::Dunes,
            colour_low: None,
            colour_high: None,
            colour_steep: None,
            colour_wet: None,
            colour_wind: None,
            roughness: None,
            ao_strength: default_ao_strength(),
            ripple_wavelength: None,
            ripple_strength: None,
            strata_scale: None,
            strata_strength: None,
            snow_line: None,
            rock_normal_file: None,
            rock_normal_scale: None,
            rock_normal_strength: None,
        }
    }
}

/// Resolved palette & micro-detail values for texture baking.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedMaterial {
    pub colour_low: [f32; 3],
    pub colour_high: [f32; 3],
    pub colour_steep: [f32; 3],
    pub colour_wet: [f32; 3],
    pub colour_wind: [f32; 3],
    pub roughness: f32,
    pub ao_strength: f32,
    pub ripple_wavelength: f32,
    pub ripple_strength: f32,
    pub strata_scale: f32,
    pub strata_strength: f32,
    pub snow_line: Option<f32>,
}

impl MaterialSpec {
    pub fn resolve(&self) -> ResolvedMaterial {
        let base = match self.preset {
            MaterialPreset::Dunes => ResolvedMaterial {
                colour_low: [0.56, 0.34, 0.16],
                colour_high: [0.80, 0.54, 0.27],
                colour_steep: [0.46, 0.25, 0.11],
                colour_wet: [0.34, 0.21, 0.11],
                colour_wind: [0.88, 0.64, 0.35],
                roughness: 0.88,
                ao_strength: 0.32,
                ripple_wavelength: 0.45,
                ripple_strength: 0.55,
                strata_scale: 0.0,
                strata_strength: 0.0,
                snow_line: None,
            },
            MaterialPreset::Mountain => ResolvedMaterial {
                colour_low: [0.10, 0.14, 0.08],
                colour_high: [0.28, 0.25, 0.22],
                colour_steep: [0.16, 0.14, 0.13],
                colour_wet: [0.09, 0.11, 0.08],
                colour_wind: [0.24, 0.22, 0.20],
                roughness: 0.90,
                ao_strength: 0.48,
                ripple_wavelength: 0.0,
                ripple_strength: 0.0,
                strata_scale: 0.0,
                strata_strength: 0.0,
                snow_line: Some(1200.0),
            },
            MaterialPreset::Canyon => ResolvedMaterial {
                colour_low: [0.45, 0.22, 0.12],
                colour_high: [0.68, 0.36, 0.18],
                colour_steep: [0.55, 0.24, 0.11],
                colour_wet: [0.22, 0.17, 0.12],
                colour_wind: [0.74, 0.44, 0.24],
                roughness: 0.88,
                ao_strength: 0.45,
                ripple_wavelength: 0.0,
                ripple_strength: 0.0,
                strata_scale: 6.5,
                strata_strength: 0.55,
                snow_line: None,
            },
            MaterialPreset::Coast => ResolvedMaterial {
                colour_low: [0.52, 0.44, 0.30],
                colour_high: [0.22, 0.29, 0.15],
                colour_steep: [0.28, 0.27, 0.25],
                colour_wet: [0.24, 0.20, 0.14],
                colour_wind: [0.32, 0.34, 0.20],
                roughness: 0.82,
                ao_strength: 0.38,
                ripple_wavelength: 0.35,
                ripple_strength: 0.25,
                strata_scale: 4.0,
                strata_strength: 0.25,
                snow_line: None,
            },
            MaterialPreset::Basalt => ResolvedMaterial {
                colour_low: [0.11, 0.12, 0.13],
                colour_high: [0.19, 0.20, 0.21],
                colour_steep: [0.08, 0.09, 0.10],
                colour_wet: [0.05, 0.07, 0.08],
                colour_wind: [0.24, 0.25, 0.22],
                roughness: 0.72,
                ao_strength: 0.48,
                ripple_wavelength: 0.0,
                ripple_strength: 0.0,
                strata_scale: 2.8,
                strata_strength: 0.22,
                snow_line: None,
            },
            MaterialPreset::Karst => ResolvedMaterial {
                colour_low: [0.22, 0.34, 0.24],
                colour_high: [0.58, 0.57, 0.53],
                colour_steep: [0.46, 0.45, 0.43],
                colour_wet: [0.10, 0.42, 0.46],
                colour_wind: [0.68, 0.66, 0.61],
                roughness: 0.78,
                ao_strength: 0.46,
                ripple_wavelength: 0.0,
                ripple_strength: 0.0,
                strata_scale: 4.5,
                strata_strength: 0.32,
                snow_line: None,
            },
            MaterialPreset::Coral => ResolvedMaterial {
                colour_low: [0.14, 0.19, 0.24],
                colour_high: [0.76, 0.56, 0.42],
                colour_steep: [0.48, 0.29, 0.23],
                colour_wet: [0.09, 0.22, 0.28],
                colour_wind: [0.85, 0.69, 0.54],
                roughness: 0.82,
                ao_strength: 0.48,
                ripple_wavelength: 0.0,
                ripple_strength: 0.0,
                strata_scale: 3.8,
                strata_strength: 0.38,
                snow_line: None,
            },
            MaterialPreset::Meadow | MaterialPreset::Custom => ResolvedMaterial {
                colour_low: [0.15, 0.25, 0.10],
                colour_high: [0.27, 0.34, 0.16],
                colour_steep: [0.26, 0.24, 0.21],
                colour_wet: [0.11, 0.18, 0.08],
                colour_wind: [0.32, 0.36, 0.18],
                roughness: 0.88,
                ao_strength: 0.35,
                ripple_wavelength: 0.0,
                ripple_strength: 0.0,
                strata_scale: 0.0,
                strata_strength: 0.0,
                snow_line: None,
            },
        };
        ResolvedMaterial {
            colour_low: self.colour_low.unwrap_or(base.colour_low),
            colour_high: self.colour_high.unwrap_or(base.colour_high),
            colour_steep: self.colour_steep.unwrap_or(base.colour_steep),
            colour_wet: self.colour_wet.unwrap_or(base.colour_wet),
            colour_wind: self.colour_wind.unwrap_or(base.colour_wind),
            roughness: self.roughness.unwrap_or(base.roughness).clamp(0.05, 1.0),
            ao_strength: self.ao_strength.clamp(0.0, 1.0),
            ripple_wavelength: self.ripple_wavelength.unwrap_or(base.ripple_wavelength),
            ripple_strength: self.ripple_strength.unwrap_or(base.ripple_strength),
            strata_scale: self.strata_scale.unwrap_or(base.strata_scale),
            strata_strength: self.strata_strength.unwrap_or(base.strata_strength),
            snow_line: self.snow_line.or(base.snow_line),
        }
    }
}

/// Mask-driven clumped scatter specification for `Build::Copies`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScatterSpec {
    pub name: String,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default = "default_scatter_count")]
    pub count: u32,
    /// Number of organic clump centres (`0` = smoothly mask-weighted without tight clumps).
    #[serde(default = "default_clumps")]
    pub clumps: u32,
    /// Spread radius of each clump in metres.
    #[serde(default = "default_clump_radius")]
    pub clump_radius: f32,
    /// `[min_scale, max_scale]` multiplier for placed instances.
    #[serde(default = "default_scale_range")]
    pub scale: [f32; 2],
    /// How strongly the object tilts to the ground normal (`0` upright, `1` flush with slope).
    #[serde(default = "default_align")]
    pub align_to_slope: f32,
    /// Metres to sink the base into the ground so sloped rocks/tufts never float.
    #[serde(default = "default_sink")]
    pub sink: f32,
    /// Allowed terrain slope in degrees `[min, max]`.
    #[serde(default = "default_slope_range")]
    pub slope_range: [f32; 2],
    /// Allowed normalized terrain height `[0, 1]`.
    #[serde(default = "default_unit_range")]
    pub height_range: [f32; 2],
    /// Allowed wetness mask `[0, 1]`.
    #[serde(default = "default_unit_range")]
    pub wetness_range: [f32; 2],
    /// Allowed wind-exposure mask `[0, 1]` (1 = windward, 0 = leeward).
    #[serde(default = "default_unit_range")]
    pub wind_range: [f32; 2],
    /// Optional `[min_x, min_y, max_x, max_y]` scatter footprint in metres.
    #[serde(default)]
    pub bounds: Option<[f32; 4]>,
    /// Minimum horizontal spacing between instances in metres.
    #[serde(default = "default_min_spacing")]
    pub min_spacing: f32,
    #[serde(default = "default_scatter_seed")]
    pub seed: u32,
}

fn default_scatter_count() -> u32 {
    1000
}
fn default_clumps() -> u32 {
    32
}
fn default_clump_radius() -> f32 {
    6.0
}
fn default_scale_range() -> [f32; 2] {
    [0.6, 1.35]
}
fn default_align() -> f32 {
    0.85
}
fn default_sink() -> f32 {
    0.04
}
fn default_slope_range() -> [f32; 2] {
    [0.0, 32.0]
}
fn default_unit_range() -> [f32; 2] {
    [0.0, 1.0]
}
fn default_min_spacing() -> f32 {
    0.35
}
fn default_scatter_seed() -> u32 {
    701
}

impl LandSpec {
    /// World bounding box `[min_x, min_y, max_x, max_y]`.
    pub fn world_bounds(&self) -> [f32; 4] {
        let hx = 0.5 * self.size[0];
        let hy = 0.5 * self.size[1];
        [
            self.origin[0] - hx,
            self.origin[1] - hy,
            self.origin[0] + hx,
            self.origin[1] + hy,
        ]
    }

    /// Primary focus centre (first focus zone if any, else landscape origin).
    pub fn primary_focus(&self) -> [f32; 2] {
        self.focus.first().map_or(self.origin, |f| f.at)
    }

    /// Validates ranges, schema, and layer integrity.
    pub fn validate(&self) -> Result<(), Error> {
        let bad = |msg: String| {
            Error::new(
                Failure::Refused,
                "model.surface",
                msg,
                "check the *.land.json specification (see `rendom guide land`)",
            )
        };
        if self.schema != LAND_SCHEMA {
            return Err(bad(format!(
                "unsupported land schema \"{}\" (expected \"{LAND_SCHEMA}\")",
                self.schema
            )));
        }
        if !(self.size[0].is_finite() && self.size[1].is_finite())
            || self.size[0] < 10.0
            || self.size[1] < 10.0
            || self.size[0] > 100_000.0
            || self.size[1] > 100_000.0
        {
            return Err(bad(format!(
                "land size {:?} m must be within [10, 100000] metres per axis",
                self.size
            )));
        }
        if self.grid < 32 || self.grid > 4096 {
            return Err(bad(format!(
                "grid resolution {} must be in 32..=4096",
                self.grid
            )));
        }
        if let Some(dg) = self.detail_grid
            && !(32..=4096).contains(&dg)
        {
            return Err(bad(format!(
                "detail_grid resolution {dg} must be in 32..=4096"
            )));
        }
        if self.lod.tile_cells < 4 || self.lod.tile_cells > 64 || !self.lod.tile_cells.is_multiple_of(2) {
            return Err(bad(format!(
                "lod.tile_cells {} must be an even integer in 4..=64",
                self.lod.tile_cells
            )));
        }
        if !(self.lod.min_cell.is_finite() && self.lod.min_cell > 0.01) {
            return Err(bad("lod.min_cell must be > 0.01 metres".to_owned()));
        }
        if !(self.lod.max_cell.is_finite() && self.lod.max_cell >= self.lod.min_cell) {
            return Err(bad("lod.max_cell must be >= lod.min_cell".to_owned()));
        }
        for ring in &self.rings {
            if ring.name.trim().is_empty() {
                return Err(bad("every ring must have a non-empty name".to_owned()));
            }
            if !(ring.radius.is_finite() && ring.radius > 0.0) {
                return Err(bad(format!("ring \"{}\" radius must be > 0", ring.name)));
            }
            if ring.texture_size < 64 || ring.texture_size > 4096 {
                return Err(bad(format!(
                    "ring \"{}\" texture_size {} must be in 64..=4096",
                    ring.name, ring.texture_size
                )));
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            match layer {
                LayerSpec::Flatten { size, .. } if size[0] <= 0.0 || size[1] <= 0.0 => {
                    return Err(bad(format!("layer {i} (flatten): size must be positive")));
                }
                LayerSpec::Path { points, width, .. } => {
                    if points.len() < 2 {
                        return Err(bad(format!(
                            "layer {i} (path): requires at least 2 points"
                        )));
                    }
                    if *width <= 0.0 {
                        return Err(bad(format!("layer {i} (path): width must be > 0")));
                    }
                }
                LayerSpec::Slang { file, function, .. } => {
                    if file.trim().is_empty() || function.trim().is_empty() {
                        return Err(bad(format!(
                            "layer {i} (slang): file and function must be non-empty"
                        )));
                    }
                }
                LayerSpec::Heightmap { file, .. } if file.trim().is_empty() => {
                    return Err(bad(format!(
                        "layer {i} (heightmap): file must be non-empty"
                    )));
                }
                LayerSpec::Skyline { points, width, .. } => {
                    if points.len() < 2 {
                        return Err(bad(format!(
                            "layer {i} (skyline): requires at least 2 [x, y, z] points"
                        )));
                    }
                    if *width <= 0.0 {
                        return Err(bad(format!("layer {i} (skyline): width must be > 0")));
                    }
                }
                LayerSpec::Gravity { scale, .. } if !scale.is_finite() || *scale <= 0.0 => {
                    return Err(bad(format!("layer {i} (gravity): scale must be > 0")));
                }
                LayerSpec::Overhang { scale, cell, .. } if *scale <= 0.0 || *cell <= 0.0 => {
                    return Err(bad(format!(
                        "layer {i} (overhang): scale and cell must be > 0"
                    )));
                }
                LayerSpec::Ridges { crests, river, soften, .. } => {
                    if !(0.0..=500.0).contains(soften) {
                        return Err(bad(format!(
                            "layer {i} (ridges): soften must be 0 to 500 metres, not {soften}"
                        )));
                    }
                    if crests.is_empty() {
                        return Err(bad(format!("layer {i} (ridges): needs at least 1 crest")));
                    }
                    for (ci, c) in crests.iter().enumerate() {
                        if c.points.len() < 2 {
                            return Err(bad(format!(
                                "layer {i} (ridges): crest {ci} needs at least 2 points"
                            )));
                        }
                    }
                    if let Some(r) = river
                        && r.points.len() < 2
                    {
                        return Err(bad(format!(
                            "layer {i} (ridges): river needs at least 2 points"
                        )));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Returns effective rings sorted from innermost to outermost, with sensible defaults
    /// when `rings` is empty.
    pub fn effective_rings(&self) -> Vec<RingConfig> {
        if !self.rings.is_empty() {
            let mut rings = self.rings.clone();
            rings.sort_by(|a, b| a.radius.total_cmp(&b.radius));
            return rings;
        }
        let max_half = 0.5 * self.size[0].max(self.size[1]);
        if max_half <= 300.0 {
            vec![RingConfig {
                name: "land".to_owned(),
                radius: max_half * 1.5,
                texture_size: 1024,
                ripple_wavelength: None,
                ripple_strength: None,
            }]
        } else if max_half <= 2500.0 {
            vec![
                RingConfig {
                    name: "near".to_owned(),
                    radius: (max_half * 0.25).clamp(100.0, 260.0),
                    texture_size: 2048,
                    ripple_wavelength: None,
                    ripple_strength: None,
                },
                RingConfig {
                    name: "far".to_owned(),
                    radius: max_half * 1.5,
                    texture_size: 1024,
                    ripple_wavelength: Some(0.0),
                    ripple_strength: Some(0.0),
                },
            ]
        } else {
            vec![
                RingConfig {
                    name: "near".to_owned(),
                    radius: 240.0,
                    texture_size: 2048,
                    ripple_wavelength: None,
                    ripple_strength: None,
                },
                RingConfig {
                    name: "mid".to_owned(),
                    radius: 2200.0,
                    texture_size: 1024,
                    ripple_wavelength: Some(0.0),
                    ripple_strength: Some(0.0),
                },
                RingConfig {
                    name: "far".to_owned(),
                    radius: max_half * 1.5,
                    texture_size: 1024,
                    ripple_wavelength: Some(0.0),
                    ripple_strength: Some(0.0),
                },
            ]
        }
    }

    /// Builds a complete, crack-free multi-ring landscape spec directly from a 16-bit or 8-bit
    /// elevation picture (such as public-domain USGS 3DEP or Copernicus DEM) in one step:
    /// fine near grid around `camera`, ridge/face focus around `target`, 3D normal-direction
    /// `RockCliff` strata/fractures on steep mountain walls, and optional flat yard around `flatten`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_heightmap(
        file: String,
        size: [f32; 2],
        min_height: f32,
        relief: f32,
        camera: [f32; 2],
        target: Option<[f32; 2]>,
        preset: MaterialPreset,
        flatten: Option<[f32; 4]>,
        seed: u32,
    ) -> Result<Self, Error> {
        let span = size[0].max(size[1]);
        let near_cell = if span >= 8000.0 {
            1.2
        } else if span >= 1000.0 {
            0.8
        } else {
            0.4
        };
        let mut focus = vec![FocusZone {
            at: camera,
            radius: (span * 0.008).clamp(35.0, 140.0),
            cell: near_cell,
        }];
        if let Some(tgt) = target {
            let mid_pt = [0.5 * (camera[0] + tgt[0]), 0.5 * (camera[1] + tgt[1])];
            focus.push(FocusZone {
                at: mid_pt,
                radius: (span * 0.10).clamp(80.0, 2600.0),
                cell: (span / 1600.0).clamp(2.0, 18.0),
            });
            focus.push(FocusZone {
                at: tgt,
                radius: (span * 0.16).clamp(120.0, 4200.0),
                cell: (span / 2100.0).clamp(1.5, 13.0),
            });
        }

        let mut layers = vec![LayerSpec::Heightmap {
            file,
            min_height,
            max_height: min_height + relief.max(1.0),
            blend: BlendMode::Replace,
            bounds: None,
        }];
        if matches!(preset, MaterialPreset::Mountain | MaterialPreset::Canyon) && relief >= 80.0 {
            // Let the real elevation speak: gentle fall-line hydraulic erosion carves crisp
            // couloirs, drainage ribs, and talus gullies without adding artificial pebble-like lumps.
            layers.push(LayerSpec::Erosion {
                iterations: 55,
                rain: 0.008,
                evaporation: 0.035,
                capacity: 2.2,
                dissolve: 0.14,
                deposit: 0.22,
                talus_degrees: 44.0,
                thermal_iterations: 6,
                thermal_rate: 0.12,
                gpu: true,
            });
        }
        if let Some([fx, fy, fw, fd]) = flatten {
            layers.push(LayerSpec::Flatten {
                at: [fx, fy],
                size: [fw.max(4.0), fd.max(4.0)],
                yaw: 0.0,
                height: None,
                falloff: (fw.max(fd) * 0.6).clamp(6.0, 30.0),
            });
        }

        let mut material = MaterialSpec {
            preset,
            ..MaterialSpec::default()
        };
        if preset == MaterialPreset::Mountain {
            material.colour_low = Some([0.10, 0.14, 0.08]);
            material.colour_high = Some([0.28, 0.25, 0.22]);
            material.colour_steep = Some([0.16, 0.14, 0.13]);
            material.colour_wet = Some([0.09, 0.11, 0.08]);
            material.colour_wind = Some([0.24, 0.22, 0.20]);
            material.roughness = Some(0.90);
            material.ao_strength = 0.50;
            // Zero level strata by default; steep rock detail comes from erosion + fine fracture normal!
            material.strata_scale = Some(0.0);
            material.strata_strength = Some(0.0);
            material.snow_line = Some(min_height + relief * 0.42);
        }

        let rings = if span >= 8000.0 {
            vec![
                RingConfig {
                    name: "near".to_owned(),
                    radius: 420.0,
                    texture_size: 2048,
                    ripple_wavelength: None,
                    ripple_strength: None,
                },
                RingConfig {
                    name: "mid".to_owned(),
                    radius: span * 0.52,
                    texture_size: 2048,
                    ripple_wavelength: Some(0.0),
                    ripple_strength: Some(0.0),
                },
                RingConfig {
                    name: "far".to_owned(),
                    radius: span * 0.90,
                    texture_size: 1024,
                    ripple_wavelength: Some(0.0),
                    ripple_strength: Some(0.0),
                },
            ]
        } else {
            Vec::new()
        };

        let spec = Self {
            schema: LAND_SCHEMA.to_owned(),
            seed,
            size,
            origin: [0.0, 0.0],
            grid: if span >= 8000.0 { 1600 } else { 512 },
            detail_grid: Some(if span >= 8000.0 { 1024 } else { 256 }),
            wind_degrees: 225.0,
            focus,
            lod: LodConfig {
                min_cell: near_cell,
                max_cell: (span / 60.0).clamp(16.0, 480.0),
                tile_cells: if span >= 2000.0 { 16 } else { 8 },
                ridge_threshold: (relief * 0.0016).clamp(0.4, 5.0),
                max_triangles: if span >= 8000.0 { 560_000 } else { 240_000 },
                distance_ratio: 0.042,
            },
            rings,
            layers,
            material,
            scatter: Vec::new(),
        };
        spec.validate()?;
        Ok(spec)
    }
}

/// Loads and validates a `*.land.json` file.
pub fn read_land_spec(path: &Path) -> Result<LandSpec, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        Error::new(
            if e.kind() == std::io::ErrorKind::NotFound {
                Failure::NotFound
            } else {
                Failure::Engine
            },
            "model.surface",
            format!("{}: {e}", path.display()),
            "check the path to the *.land.json file",
        )
    })?;
    let spec: LandSpec = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| {
        Error::new(
            Failure::Refused,
            "model.surface",
            format!("{}: invalid land JSON: {e}", path.display()),
            "fix the JSON syntax or fields (see `rendom guide land`)",
        )
    })?;
    spec.validate()?;
    Ok(spec)
}
