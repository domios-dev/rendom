//! Composition search (`rendom compose find`): explores camera placement, lenses, height,
//! orbit, lighting direction & time of day, moving shots, and fixed-camera set arrangements.
//!
//! Renders fast small candidates on a single warm GPU `Cache`, throws out broken frames via
//! calibrated rules, selects 9–12 visually distinct views (respecting learned taste order while
//! always keeping 2–3 outsiders), and produces one sheet with large numbers + a sidecar session.

use crate::commands::compose::metrics::{
    AnalyzeInput, FrameFeatures, FrameReport, Thresholds, analyze_frame,
};
use crate::commands::compose::overlay::{SearchTile, render_search_sheet};
use crate::commands::compose::taste::TasteProfile;
use crate::commands::draw::id_names_for_scene;
use crate::commands::log;
use crate::load::{self, Laid};
use rendom_core::{Camera, Error, Failure, FilmTime, Name, When};
use rendom_gpu::{Device, DeviceOptions};
use rendom_layout::{CameraIntent, object_world_box, solve_camera_intent};
use rendom_render::{Cache, Drawn, FileFormat, Film, Quality, Renderer, Way};
use rendom_scene::{Build, CameraKey, Ease, Scene, WorldBox, state_at};
use rendom_sheet::write_sheet_png;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Supported mood presets that bias candidate exploration (never a rigid wall).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mood {
    Any,
    Calm,
    Threat,
    Lonely,
    Heroic,
    Intimate,
    Dramatic,
}

impl Mood {
    pub fn parse(s: &str) -> Result<Self, Error> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "any" => Ok(Self::Any),
            "calm" => Ok(Self::Calm),
            "threat" => Ok(Self::Threat),
            "lonely" => Ok(Self::Lonely),
            "heroic" | "epic" => Ok(Self::Heroic),
            "intimate" => Ok(Self::Intimate),
            "dramatic" => Ok(Self::Dramatic),
            other => Err(Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown --mood \"{other}\""),
                "use --mood calm, threat, lonely, heroic, intimate, or dramatic",
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::Calm => "calm",
            Self::Threat => "threat",
            Self::Lonely => "lonely",
            Self::Heroic => "heroic",
            Self::Intimate => "intimate",
            Self::Dramatic => "dramatic",
        }
    }
}

/// Search mode: camera+light views, moving camera range, or fixed-camera object arrangement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    Camera,
    Move,
    Arrange,
}

/// One lighting & time-of-day variation applied to the scene's key/sky/rim lights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightPreset {
    pub name: String,
    /// Relative azimuth offset in degrees from camera forward (`+` right, `-` left, `180` behind).
    pub rel_azimuth_deg: f64,
    /// Elevation above horizon in degrees.
    pub elevation_deg: f64,
    /// Absolute world direction pointing toward the light (unit vector).
    pub direction: [f32; 3],
    /// Key light RGB colour multiplier.
    pub colour: [f32; 3],
    /// Relative multiplier on scene's existing key strength.
    pub strength_scale: f32,
    /// Optional rim light strength for night / backlit contrast.
    pub rim_strength: Option<f32>,
    /// Optional daylight sky tint `(low, high, glow)` if the scene has a lit sky.
    pub sky_tint: Option<([f32; 3], [f32; 3], [f32; 3])>,
    /// Normalized side-lightness `0..1` (1 = pure 90° raking side light).
    pub side_score: f64,
    /// Normalized warmth `-1..+1` (`+1` warm gold/amber, `-1` cool blue).
    pub warmth: f64,
}

/// Editable camera wishes stored in the session so `compose choose` writes clean wishes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedWishes {
    pub subject: String,
    pub eye_z: f64,
    pub vfov: f64,
    pub round: f64,
    pub height: f64,
    pub x: f64,
    pub horizon_y: f64,
}

/// One object placement override for `--mode arrange`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectPlacement {
    pub name: String,
    pub at: [f64; 3],
    pub yaw: f32,
}

/// Complete specification of one candidate view in a search sheet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateSpec {
    pub number: usize,
    pub mode: SearchMode,
    pub camera: Camera,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_camera: Option<Camera>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wishes: Option<SavedWishes>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_wishes: Option<SavedWishes>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub placements: Vec<ObjectPlacement>,
    pub light: LightPreset,
    pub is_outsider: bool,
    pub features: FrameFeatures,
    pub warnings: Vec<String>,
    pub summary_line: String,
}

/// Sidecar session JSON saved beside the contact sheet (`<sheet>.compose.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeSession {
    pub schema: String,
    pub scene: String,
    pub shot: String,
    pub subject: String,
    pub mood: String,
    pub mode: SearchMode,
    pub seed: u64,
    pub frame: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_frame: Option<u32>,
    pub light_search: bool,
    pub sheet_png: String,
    pub candidates: Vec<CandidateSpec>,
}

/// Deterministic SplitMix64 PRNG.
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
}

/// Builds lighting/time-of-day presets relative to the scene's baseline camera forward vector.
pub fn build_light_presets(
    scene: &Scene,
    base_cam: &Camera,
    enable_light_search: bool,
    mood: Mood,
) -> Vec<LightPreset> {
    let key_look = scene.looks.values().find(|l| l.kind.as_str() == "light.key");
    let orig_dir = key_look
        .and_then(|l| l.values.get(&Name::new("direction").unwrap()))
        .filter(|v| v.len() == 3)
        .map(|v| normalize3([v[0], v[1], v[2]]))
        .unwrap_or_else(|| normalize3([0.65, -0.45, 0.55]));
    let orig_col = key_look
        .and_then(|l| l.values.get(&Name::new("colour").unwrap()))
        .filter(|v| v.len() == 3)
        .map(|v| [v[0], v[1], v[2]])
        .unwrap_or([1.0, 0.92, 0.80]);

    let [right, forward, _up] = base_cam.axes();
    let f_xy = normalize2([f64::from(forward[0]), f64::from(forward[1])]);
    let r_xy = normalize2([f64::from(right[0]), f64::from(right[1])]);

    let make_dir = |rel_az_deg: f64, elev_deg: f64| -> [f32; 3] {
        let az = rel_az_deg.to_radians();
        let el = elev_deg.to_radians();
        let ce = el.cos();
        // az = 0 points along camera forward (backlit); az = 180 points behind camera (frontlit);
        // az = +90 points to camera right; az = -90 points to camera left.
        let hx = f_xy[0] * az.cos() + r_xy[0] * az.sin();
        let hy = f_xy[1] * az.cos() + r_xy[1] * az.sin();
        normalize3([(hx * ce) as f32, (hy * ce) as f32, el.sin() as f32])
    };

    let orig_side = {
        let h_dot_r = f64::from(orig_dir[0]) * r_xy[0] + f64::from(orig_dir[1]) * r_xy[1];
        h_dot_r.abs().clamp(0.0, 1.0)
    };
    let orig_el = f64::from(orig_dir[2]).clamp(-1.0, 1.0).asin().to_degrees();

    let as_is = LightPreset {
        name: "scene".into(),
        rel_azimuth_deg: 0.0,
        elevation_deg: orig_el,
        direction: orig_dir,
        colour: orig_col,
        strength_scale: 1.0,
        rim_strength: None,
        sky_tint: None,
        side_score: orig_side,
        warmth: (f64::from(orig_col[0]) - f64::from(orig_col[2])).clamp(-1.0, 1.0),
    };
    if !enable_light_search {
        return vec![as_is];
    }

    let mut presets = vec![
        as_is,
        LightPreset {
            name: "raking_left".into(),
            rel_azimuth_deg: -82.0,
            elevation_deg: 14.0,
            direction: make_dir(-82.0, 14.0),
            colour: [1.0, 0.78, 0.46],
            strength_scale: 1.15,
            rim_strength: Some(1.6),
            sky_tint: Some(([0.58, 0.46, 0.36], [0.03, 0.08, 0.24], [1.15, 0.62, 0.24])),
            side_score: 0.98,
            warmth: 0.65,
        },
        LightPreset {
            name: "raking_right".into(),
            rel_azimuth_deg: 78.0,
            elevation_deg: 18.0,
            direction: make_dir(78.0, 18.0),
            colour: [1.0, 0.88, 0.68],
            strength_scale: 1.1,
            rim_strength: Some(1.4),
            sky_tint: Some(([0.40, 0.52, 0.72], [0.03, 0.10, 0.30], [0.98, 0.72, 0.40])),
            side_score: 0.95,
            warmth: 0.32,
        },
        LightPreset {
            name: "backlit_gold".into(),
            rel_azimuth_deg: 32.0,
            elevation_deg: 11.0,
            direction: make_dir(32.0, 11.0),
            colour: [1.0, 0.56, 0.22],
            strength_scale: 1.25,
            rim_strength: Some(2.6),
            sky_tint: Some(([0.72, 0.38, 0.18], [0.02, 0.05, 0.18], [1.30, 0.54, 0.18])),
            side_score: 0.72,
            warmth: 0.85,
        },
        LightPreset {
            name: "blue_dusk".into(),
            rel_azimuth_deg: -108.0,
            elevation_deg: 9.0,
            direction: make_dir(-108.0, 9.0),
            colour: [0.95, 0.58, 0.32],
            strength_scale: 0.88,
            rim_strength: Some(2.2),
            sky_tint: Some(([0.22, 0.30, 0.50], [0.015, 0.03, 0.12], [0.85, 0.42, 0.22])),
            side_score: 0.90,
            warmth: -0.20,
        },
    ];

    if matches!(mood, Mood::Calm | Mood::Intimate) {
        presets.push(LightPreset {
            name: "high_sculpt".into(),
            rel_azimuth_deg: 122.0,
            elevation_deg: 34.0,
            direction: make_dir(122.0, 34.0),
            colour: [1.0, 0.94, 0.84],
            strength_scale: 1.0,
            rim_strength: Some(0.8),
            sky_tint: Some(([0.44, 0.56, 0.76], [0.04, 0.12, 0.34], [0.92, 0.78, 0.58])),
            side_score: 0.75,
            warmth: 0.12,
        });
    }
    presets
}

/// Applies a lighting preset to an in-memory `Scene` (leaving night skies dark if already dark).
pub fn apply_light_preset(scene: &mut Scene, base_looks: &BTreeMap<Name, rendom_scene::Look>, preset: &LightPreset) {
    scene.looks = base_looks.clone();
    if preset.name == "scene" {
        return;
    }
    let dir_name = Name::new("direction").unwrap();
    let col_name = Name::new("colour").unwrap();
    let str_name = Name::new("strength").unwrap();
    let glow_way_name = Name::new("glow_way").unwrap();
    let low_name = Name::new("low").unwrap();
    let high_name = Name::new("high").unwrap();
    let glow_name = Name::new("glow").unwrap();

    for look in scene.looks.values_mut() {
        match look.kind.as_str() {
            "light.key" => {
                look.values.insert(dir_name.clone(), preset.direction.to_vec());
                look.values.insert(col_name.clone(), preset.colour.to_vec());
                let cur_s = look
                    .values
                    .get(&str_name)
                    .and_then(|v| v.first().copied())
                    .unwrap_or(2.0);
                look.values.insert(str_name.clone(), vec![(cur_s * preset.strength_scale).max(0.2)]);
            }
            "light.rim" => {
                if let Some(rs) = preset.rim_strength {
                    // Counter-direction rim opposite the key light horizontally
                    let rim_dir = normalize3([-preset.direction[0], -preset.direction[1], 0.45]);
                    look.values.insert(dir_name.clone(), rim_dir.to_vec());
                    let cur_s = look
                        .values
                        .get(&str_name)
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0.0);
                    if cur_s > 0.01 || rs > 0.0 {
                        look.values.insert(str_name.clone(), vec![cur_s.max(rs)]);
                    }
                }
            }
            "light.sky" => {
                // Only tint skies that are actually lit (preserve night/black skies like one4).
                let sky_bright = look
                    .values
                    .get(&low_name)
                    .into_iter()
                    .flatten()
                    .chain(look.values.get(&high_name).into_iter().flatten())
                    .copied()
                    .fold(0.0f32, f32::max);
                if sky_bright > 0.02
                    && let Some((low, high, glow)) = preset.sky_tint
                {
                    look.values.insert(low_name.clone(), low.to_vec());
                    look.values.insert(high_name.clone(), high.to_vec());
                    look.values.insert(glow_name.clone(), glow.to_vec());
                    look.values.insert(glow_way_name.clone(), preset.direction.to_vec());
                }
            }
            _ => {}
        }
    }
}

/// Computes an exact-aspect small render size whose long edge is near `target_long`.
pub fn exact_aspect_size(frame: [u32; 2], target_long: u32) -> [u32; 2] {
    let [fw, fh] = [frame[0].max(1), frame[1].max(1)];
    let (mut a, mut b) = (u64::from(fw), u64::from(fh));
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    let (rw, rh) = (u64::from(fw) / a, u64::from(fh) / a);
    let r_long = rw.max(rh).max(1);
    let k = ((u64::from(target_long) + r_long / 2) / r_long).max(1);
    [(rw * k) as u32, (rh * k) as u32]
}

fn normalize2(v: [f64; 2]) -> [f64; 2] {
    let l = v[0].hypot(v[1]);
    if l > 1e-9 { [v[0] / l, v[1] / l] } else { [0.0, 1.0] }
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-6 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 1.0] }
}

/// Estimates floor Z from any `stage` or `Build::Plane` object so cameras stay above ground.
fn floor_z_of(scene: &Scene) -> Option<f64> {
    scene
        .objects
        .iter()
        .filter(|o| o.class == "stage" || matches!(o.build, Build::Plane))
        .map(|o| {
            let wb = object_world_box(o);
            f64::from(wb.middle[2] + wb.size[2] * 0.5)
        })
        .reduce(f64::min)
}

/// Returns `true` if `point` lies inside the XY footprint of `boxes` (for wide landscapes where
/// the camera sits inside or just above the terrain mesh).
fn point_inside_boxes_xy(point: [f32; 3], boxes: &[WorldBox]) -> bool {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for b in boxes {
        for c in b.corners() {
            for i in 0..3 {
                lo[i] = lo[i].min(c[i]);
                hi[i] = hi[i].max(c[i]);
            }
        }
    }
    point[0] > lo[0] && point[0] < hi[0] && point[1] > lo[1] && point[1] < hi[1]
}

/// Generates a rich stratified pool of camera candidates (editable wishes when possible, or
/// anchored landscape orbits when camera starts inside a massive terrain box).
pub(crate) struct RawProposal {
    pub(crate) camera: Camera,
    pub(crate) end_camera: Option<Camera>,
    pub(crate) wishes: Option<SavedWishes>,
    pub(crate) end_wishes: Option<SavedWishes>,
    pub(crate) placements: Vec<ObjectPlacement>,
    pub(crate) light_idx: usize,
    pub(crate) eye_z_rel: f64,
    pub(crate) round_deg: f64,
    pub(crate) desired_height: f64,
    pub(crate) desired_x: f64,
    pub(crate) desired_horizon: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_camera_proposals(
    scene: &Scene,
    subject: &str,
    subject_boxes: &[WorldBox],
    base_cam: &Camera,
    aspect: f64,
    mood: Mood,
    light_count: usize,
    seed: u64,
    focus_world: Option<[f64; 3]>,
) -> Vec<RawProposal> {
    let mut rng = Rng::new(seed);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for b in subject_boxes {
        for c in b.corners() {
            for i in 0..3 {
                lo[i] = lo[i].min(f64::from(c[i]));
                hi[i] = hi[i].max(f64::from(c[i]));
            }
        }
    }
    let mid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    let sub_h = (hi[2] - lo[2]).max(0.1);
    let sub_span = (hi[0] - lo[0]).hypot(hi[1] - lo[1]);
    let inside_huge = point_inside_boxes_xy(base_cam.pos, subject_boxes) && sub_span > 200.0;

    // Baseline orbit angle from existing camera relative to subject midpoint
    let base_dx = f64::from(base_cam.pos[0]) - mid[0];
    let base_dy = f64::from(base_cam.pos[1]) - mid[1];
    let base_round_deg = base_dx.atan2(-base_dy).to_degrees();
    let base_eye_z = f64::from(base_cam.pos[2]);
    let floor_z = floor_z_of(scene);

    let (vfovs, heights, xs, horizons, eye_scales): (&[f64], &[f64], &[f64], &[f64], &[f64]) = match mood {
        Mood::Calm => (
            &[28.0, 34.0, 40.0, 48.0],
            &[26.0, 36.0, 46.0],
            &[34.0, 42.0, 50.0, 58.0, 66.0],
            &[38.0, 46.0, 54.0, 62.0],
            &[0.65, 0.95, 1.35],
        ),
        Mood::Threat => (
            &[24.0, 32.0, 46.0, 56.0],
            &[44.0, 56.0, 66.0],
            &[32.0, 40.0, 50.0, 60.0, 68.0],
            &[58.0, 66.0, 74.0],
            &[0.20, 0.38, 0.60],
        ),
        Mood::Lonely => (
            &[36.0, 46.0, 56.0, 64.0],
            &[14.0, 20.0, 28.0],
            &[28.0, 34.0, 66.0, 72.0],
            &[30.0, 42.0, 58.0, 68.0],
            &[0.65, 1.15, 2.00],
        ),
        Mood::Heroic => (
            &[24.0, 32.0, 42.0, 50.0],
            &[42.0, 54.0, 64.0],
            &[34.0, 42.0, 50.0, 58.0, 66.0],
            &[56.0, 64.0, 72.0],
            &[0.25, 0.45, 0.85],
        ),
        Mood::Intimate => (
            &[20.0, 26.0, 32.0, 38.0],
            &[48.0, 58.0, 68.0],
            &[35.0, 43.0, 57.0, 65.0],
            &[36.0, 44.0, 54.0],
            &[0.72, 0.92, 1.12],
        ),
        Mood::Dramatic | Mood::Any => (
            &[24.0, 32.0, 40.0, 52.0],
            &[22.0, 34.0, 46.0, 58.0],
            &[32.0, 38.0, 50.0, 62.0, 68.0],
            &[30.0, 40.0, 52.0, 64.0],
            &[0.30, 0.70, 1.10, 1.85],
        ),
    };

    let round_offsets = [
        0.0, -14.0, 14.0, -28.0, 28.0, -44.0, 44.0, -64.0, 64.0, -88.0, 88.0, 138.0,
    ];

    let mut proposals = Vec::new();
    let target_count = 48usize;

    if inside_huge {
        // Landscape vista search stratified across 8 distinct compositional ideas (not 6 copies of
        // one frontal massif!): dark near + bright far, low ridge + big sky, valley overlook,
        // figure-vs-giant, framed gap, diagonal sweep, telephoto atmospheric stack, twilight.
        let target_pt = focus_world.unwrap_or([
            f64::from(base_cam.target[0]),
            f64::from(base_cam.target[1]),
            f64::from(base_cam.target[2]),
        ]);
        let vx = target_pt[0] - f64::from(base_cam.pos[0]);
        let vy = target_pt[1] - f64::from(base_cam.pos[1]);
        let dist_xy = vx.hypot(vy).max(10.0);
        let base_az = vx.atan2(vy);
        let right_xy = [base_az.cos(), -base_az.sin()];
        let fwd_xy = [base_az.sin(), base_az.cos()];
        // Check if scene has a foreground person/landmark near base_cam for figure-vs-giant ideas
        let person_pos: Option<[f64; 3]> = scene
            .objects
            .iter()
            .find(|o| o.class == "person")
            .map(|o| [f64::from(o.at[0]), f64::from(o.at[1]), f64::from(o.at[2])]);

        let h_scale = (sub_h / 1200.0).clamp(0.15, 1.4);
        let d_scale = (dist_xy / 3000.0).clamp(0.15, 1.4);

        for i in 0..target_count {
            let idea = i % 8;
            let (px, py, pz, vfov, hz_y, pan_deg, look_az_base, pref_light) = match idea {
                0 => {
                    // Idea 0: Dark near foreground + luminous backlit distance + generous sky
                    let side = rng.range(-45.0, 45.0) * d_scale;
                    let back = rng.range(12.0, 48.0) * d_scale;
                    let px = f64::from(base_cam.pos[0]) + right_xy[0] * side - fwd_xy[0] * back;
                    let py = f64::from(base_cam.pos[1]) + right_xy[1] * side - fwd_xy[1] * back;
                    let pz = base_eye_z + rng.range(0.5, 6.0) * h_scale;
                    let az = (target_pt[0] - px).atan2(target_pt[1] - py);
                    (px, py, pz, rng.range(48.0, 56.0), rng.range(58.0, 68.0), rng.range(-7.0, 7.0), az, 3)
                }
                1 => {
                    // Idea 1: Low ridge, huge calm evening sky (60%+ sky, low visual weight)
                    let side = rng.range(-120.0, 120.0) * d_scale;
                    let back = rng.range(30.0, 90.0) * d_scale;
                    let px = f64::from(base_cam.pos[0]) + right_xy[0] * side - fwd_xy[0] * back;
                    let py = f64::from(base_cam.pos[1]) + right_xy[1] * side - fwd_xy[1] * back;
                    let pz = base_eye_z + rng.range(1.5, 14.0) * h_scale;
                    let az = (target_pt[0] - px).atan2(target_pt[1] - py);
                    (px, py, pz, rng.range(52.0, 62.0), rng.range(64.0, 74.0), rng.range(-10.0, 10.0), az, 3)
                }
                2 => {
                    // Idea 2: High valley overlook looking down across layered ridges
                    let az_off = rng.range(-0.34, 0.34);
                    let dist = dist_xy * rng.range(0.85, 1.15);
                    let az = base_az + az_off;
                    let px = target_pt[0] - dist * az.sin();
                    let py = target_pt[1] - dist * az.cos();
                    let pz = base_eye_z + rng.range(160.0, 380.0) * h_scale;
                    (px, py, pz, rng.range(38.0, 52.0), rng.range(28.0, 42.0), rng.range(-8.0, 8.0), az, 2)
                }
                3 => {
                    // Idea 3: One small figure in foreground before the monumental peak/dunes
                    let anchor = person_pos.unwrap_or([
                        f64::from(base_cam.pos[0]) + fwd_xy[0] * 14.0,
                        f64::from(base_cam.pos[1]) + fwd_xy[1] * 14.0,
                        base_eye_z,
                    ]);
                    let stand_back = rng.range(7.0, 18.0);
                    let side = if i % 16 < 8 { -rng.range(1.8, 5.0) } else { rng.range(1.8, 5.0) };
                    let px = anchor[0] - fwd_xy[0] * stand_back + right_xy[0] * side;
                    let py = anchor[1] - fwd_xy[1] * stand_back + right_xy[1] * side;
                    let pz = anchor[2] + rng.range(1.2, 3.2);
                    let az = (target_pt[0] - px).atan2(target_pt[1] - py);
                    (px, py, pz, rng.range(34.0, 48.0), rng.range(54.0, 66.0), -side * 0.9, az, 1)
                }
                4 => {
                    // Idea 4: Strong oblique diagonal sweep across the valley
                    let az_off = if i % 16 < 8 { rng.range(-0.38, -0.20) } else { rng.range(0.20, 0.38) };
                    let dist = dist_xy * rng.range(0.75, 1.05);
                    let az = base_az + az_off;
                    let px = target_pt[0] - dist * az.sin();
                    let py = target_pt[1] - dist * az.cos();
                    let pz = base_eye_z + rng.range(60.0, 180.0) * h_scale;
                    (px, py, pz, rng.range(32.0, 46.0), rng.range(48.0, 62.0), rng.range(-9.0, 9.0), az, 1)
                }
                5 => {
                    // Idea 5: Telephoto atmospheric layer stack (compressed near/mid/far)
                    let az_off = rng.range(-0.18, 0.18);
                    let dist = dist_xy * rng.range(1.05, 1.28);
                    let az = base_az + az_off;
                    let px = target_pt[0] - dist * az.sin();
                    let py = target_pt[1] - dist * az.cos();
                    let pz = base_eye_z + rng.range(25.0, 120.0) * h_scale;
                    (px, py, pz, rng.range(18.0, 25.0), rng.range(46.0, 58.0), rng.range(-5.0, 5.0), az, 4)
                }
                6 => {
                    // Idea 6: Wide twilight dusk silhouette with low warm horizon glow
                    let az_off = rng.range(-0.28, 0.28);
                    let dist = dist_xy * rng.range(0.90, 1.20);
                    let az = base_az + az_off;
                    let px = target_pt[0] - dist * az.sin();
                    let py = target_pt[1] - dist * az.cos();
                    let pz = base_eye_z + rng.range(35.0, 140.0) * h_scale;
                    (px, py, pz, rng.range(44.0, 58.0), rng.range(58.0, 72.0), rng.range(-10.0, 10.0), az, 4)
                }
                _ => {
                    // Idea 7: Ground-level wide meadow approach (clean sky & foreground earth)
                    let side = rng.range(-80.0, 80.0) * d_scale;
                    let back = rng.range(-20.0, 60.0) * d_scale;
                    let px = f64::from(base_cam.pos[0]) + right_xy[0] * side - fwd_xy[0] * back;
                    let py = f64::from(base_cam.pos[1]) + right_xy[1] * side - fwd_xy[1] * back;
                    let pz = base_eye_z + rng.range(2.0, 16.0) * h_scale;
                    let az = (target_pt[0] - px).atan2(target_pt[1] - py);
                    (px, py, pz, rng.range(42.0, 54.0), rng.range(52.0, 64.0), rng.range(-8.0, 8.0), az, i % light_count.max(1))
                }
            };

            let dist = (target_pt[0] - px).hypot(target_pt[1] - py).max(10.0);
            let look_az = look_az_base + pan_deg.to_radians();
            // Aim so horizon_y places mass cleanly in lower half/thirds and never clips peaks
            let base_pitch = (target_pt[2] - pz).atan2(dist);
            let pitch_bias = ((hz_y - 50.0) / 50.0) * (vfov.to_radians() * 0.42);
            let pitch = (base_pitch * 0.55 + pitch_bias).clamp(-0.26, 0.42);
            let tx = px + dist * look_az.sin() * pitch.cos();
            let ty = py + dist * look_az.cos() * pitch.cos();
            let tz = pz + dist * pitch.sin();
            let cam = Camera {
                pos: [px as f32, py as f32, pz as f32],
                target: [tx as f32, ty as f32, tz as f32],
                vfov: vfov as f32,
                focus: base_cam.focus,
                aperture: base_cam.aperture,
                shift: base_cam.shift,
            };
            proposals.push(RawProposal {
                camera: cam,
                end_camera: None,
                wishes: None,
                end_wishes: None,
                placements: Vec::new(),
                light_idx: (if i < 24 { pref_light } else { i }) % light_count.max(1),
                eye_z_rel: (pz - base_eye_z) / 30.0,
                round_deg: (look_az_base - base_az).to_degrees(),
                desired_height: 45.0,
                desired_x: 50.0 + pan_deg * 2.0,
                desired_horizon: hz_y,
            });
        }
        return proposals;
    }

    // Standard subject: solve exact editable camera wishes!
    // Never place cameras underground/under-stairs when base_cam stands above a lower water/stage plane!
    let anchor_lo_z = if sub_h > 4.5 && (base_eye_z - lo[2]).abs() > 2.5 {
        (base_eye_z - 0.85).max(floor_z.unwrap_or(lo[2]))
    } else {
        floor_z.map_or(lo[2], |fz| lo[2].max(fz))
    };
    let effective_h = if sub_h > 4.5 && (base_eye_z - anchor_lo_z) < 3.5 {
        2.0
    } else {
        sub_h
    };

    for i in 0..target_count {
        let round = base_round_deg + round_offsets[i % round_offsets.len()] + rng.range(-6.0, 6.0);
        let vfov = (vfovs[(i / 2) % vfovs.len()] + rng.range(-2.0, 2.0)).clamp(18.0, 72.0);
        let height = (heights[(i / 3) % heights.len()] + rng.range(-3.0, 3.0)).clamp(12.0, 78.0);
        let x = (xs[(i / 4) % xs.len()] + rng.range(-3.0, 3.0)).clamp(22.0, 78.0);
        let horizon_y = (horizons[(i / 5) % horizons.len()] + rng.range(-3.0, 3.0)).clamp(20.0, 78.0);
        let scale = eye_scales[(i + i / 6) % eye_scales.len()] * rng.range(0.90, 1.10);
        let eye_z = (anchor_lo_z + effective_h * scale).max(anchor_lo_z + 0.18);

        let intent = CameraIntent {
            eye_z,
            vfov,
            round,
            focus: Some(base_cam.focus),
            aperture: base_cam.aperture,
            shift: [0.0, 0.0],
            subject: Name::new(subject).unwrap_or_else(|_| Name::new("subject").unwrap()),
            height,
            x,
            horizon_y,
            horizon_explicit: true,
            x_explicit: true,
        };
        if let Ok((cam, _report)) = solve_camera_intent(&intent, subject_boxes, aspect) {
            proposals.push(RawProposal {
                camera: cam,
                end_camera: None,
                wishes: Some(SavedWishes {
                    subject: subject.to_owned(),
                    eye_z: r2(eye_z),
                    vfov: r1(vfov),
                    round: r1(round),
                    height: r1(height),
                    x: r1(x),
                    horizon_y: r1(horizon_y),
                }),
                end_wishes: None,
                placements: Vec::new(),
                light_idx: i % light_count.max(1),
                eye_z_rel: scale,
                round_deg: round,
                desired_height: height,
                desired_x: x,
                desired_horizon: horizon_y,
            });
        }
    }
    proposals
}

/// Generates moving-camera start+end wish pairs (dolly-in, crane-up, orbit-reveal, pull-back).
#[allow(clippy::too_many_arguments)]
fn generate_move_proposals(
    scene: &Scene,
    subject: &str,
    subject_boxes: &[WorldBox],
    base_cam: &Camera,
    aspect: f64,
    mood: Mood,
    light_count: usize,
    seed: u64,
    focus_world: Option<[f64; 3]>,
) -> Vec<RawProposal> {
    let singles = generate_camera_proposals(
        scene,
        subject,
        subject_boxes,
        base_cam,
        aspect,
        mood,
        light_count,
        seed,
        focus_world,
    );
    let mut moves = Vec::new();
    let count = singles.len().min(28);
    for i in 0..count {
        let start = &singles[i];
        // Pair each start with a visually distinct end on the same light preset
        let end_idx = (i + 7) % singles.len();
        let end = &singles[end_idx];
        moves.push(RawProposal {
            camera: start.camera,
            end_camera: Some(end.camera),
            wishes: start.wishes.clone(),
            end_wishes: end.wishes.clone(),
            placements: Vec::new(),
            light_idx: start.light_idx,
            eye_z_rel: 0.5 * (start.eye_z_rel + end.eye_z_rel),
            round_deg: start.round_deg,
            desired_height: 0.5 * (start.desired_height + end.desired_height),
            desired_x: start.desired_x,
            desired_horizon: start.desired_horizon,
        });
    }
    moves
}

/// Generates fixed-camera set arrangement proposals ("keep the camera, move the things").
fn generate_arrange_proposals(
    scene: &Scene,
    base_cam: &Camera,
    move_names: &[String],
    light_count: usize,
    seed: u64,
) -> Vec<RawProposal> {
    let mut rng = Rng::new(seed);
    let [right, forward, _up] = base_cam.axes();
    let r_xy = normalize2([f64::from(right[0]), f64::from(right[1])]);
    let f_xy = normalize2([f64::from(forward[0]), f64::from(forward[1])]);

    let mut targets: Vec<(&str, [f64; 3], f32, f64)> = Vec::new();
    for obj in &scene.objects {
        if !move_names.is_empty() {
            if !move_names.iter().any(|n| n == obj.name.as_str()) {
                continue;
            }
        } else if obj.class == "stage" || matches!(obj.build, Build::Plane) {
            continue;
        }
        let span = f64::from(obj.size[0].hypot(obj.size[1])).max(0.25);
        targets.push((
            obj.name.as_str(),
            [f64::from(obj.at[0]), f64::from(obj.at[1]), f64::from(obj.at[2])],
            obj.yaw,
            span,
        ));
    }

    let mut proposals = Vec::new();
    let total = 36usize;
    for i in 0..total {
        let mut placements = Vec::with_capacity(targets.len());
        for (idx, &(name, at, yaw, span)) in targets.iter().enumerate() {
            if i == 0 {
                placements.push(ObjectPlacement {
                    name: name.to_owned(),
                    at,
                    yaw,
                });
                continue;
            }
            let spread = (span * 1.4).clamp(0.25, 2.5);
            let side = if idx % 2 == 0 { 1.0 } else { -1.0 };
            let dr = rng.range(-spread, spread) + side * 0.25 * spread * ((i % 3) as f64 - 1.0);
            let df = rng.range(-spread * 0.8, spread * 0.9);
            let nx = at[0] + dr * r_xy[0] + df * f_xy[0];
            let ny = at[1] + dr * r_xy[1] + df * f_xy[1];
            let nyaw = yaw + rng.range(-70.0, 70.0) as f32;
            placements.push(ObjectPlacement {
                name: name.to_owned(),
                at: [r3(nx), r3(ny), r3(at[2])],
                yaw: (nyaw * 10.0).round() / 10.0,
            });
        }
        proposals.push(RawProposal {
            camera: *base_cam,
            end_camera: None,
            wishes: None,
            end_wishes: None,
            placements,
            light_idx: i % light_count.max(1),
            eye_z_rel: 1.0,
            round_deg: 0.0,
            desired_height: 40.0,
            desired_x: 50.0,
            desired_horizon: 45.0,
        });
    }
    proposals
}

fn r1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Internal search-stage fitness prior (used ONLY for pruning/ranking during search, NEVER exposed
/// as a "beauty mark"). Rewards clean rules, strong value separation, readable silhouette, light on
/// focus, depth layers, and mood fit.
fn search_fitness(f: &FrameFeatures, mood: Mood) -> f64 {
    let mut score = 0.0;
    // Penalize warnings & critic-identified border/tangent flaws
    score -= 3.5 * f64::from(f.hard_warnings);
    score -= 1.2 * f64::from(f.warnings.saturating_sub(f.hard_warnings));
    if f.edge_bright_pull {
        score -= 0.75;
    }
    if f.edge_strip_in_sky {
        score -= 1.10;
    }
    if f.crown_touch {
        score -= 0.65;
    }
    // Value separation (three greys, avoid flat grey or blown/crushed frame)
    score += 1.6 * f.luma_range.clamp(0.0, 0.85);
    let min_mass = f.dark_share.min(f.mid_share).min(f.light_share);
    score += 0.8 * (min_mass / 0.15).min(1.0);
    // Light & silhouette readability on focus
    score += 1.2 * f.silhouette_contrast.clamp(0.0, 0.45) * 2.0;
    score += 0.9 * (f.focus_luma_delta + 0.15).clamp(0.0, 0.45) * 2.0;
    score += 0.7 * f.rim_contrast.clamp(0.0, 0.35) * 2.0;
    // Depth layers, dark-near-to-bright-far value step, & leading lines
    score += 0.40 * f64::from(f.depth_layers.min(3));
    score += 1.15 * f.near_to_far_luma_step.clamp(-0.2, 0.55);
    if f.sky_share >= 0.30 && f.sky_share <= 0.72 {
        score += 0.45;
    }
    score += 0.25 * f.leading_convergence;
    // Rest space sweet spot (20%..65%)
    let rest_ok = if f.rest_share < 0.15 {
        f.rest_share / 0.15
    } else if f.rest_share > 0.78 {
        (1.0 - f.rest_share) / 0.22
    } else {
        1.0
    };
    score += 0.65 * rest_ok.clamp(0.0, 1.0);
    // Mood fit
    match mood {
        Mood::Calm => {
            score += 0.6 * (1.0 - ((f.balance_x - 50.0).abs() / 25.0).min(1.0));
            score += 0.4 * f.rest_share;
        }
        Mood::Threat => {
            score += 0.6 * (1.0 - f.eye_z_rel.clamp(0.0, 1.5) / 1.5);
            score += 0.5 * f.dark_share;
        }
        Mood::Lonely => {
            score += 0.8 * f.rest_share;
            score += 0.5 * (1.0 - (f.subject_height / 45.0).min(1.0));
        }
        Mood::Heroic => {
            score += 0.6 * (1.0 - f.eye_z_rel.clamp(0.0, 1.5) / 1.5);
            score += 0.6 * f.rim_contrast * 3.0;
        }
        Mood::Intimate => {
            score += 0.6 * (f.subject_height / 65.0).min(1.0);
            score += 0.4 * (1.0 - (f.vfov / 55.0).min(1.0));
        }
        Mood::Dramatic => {
            score += 0.8 * f.luma_range;
            score += 0.5 * f.light_side;
        }
        Mood::Any => {}
    }
    score
}

/// Normalized diversity distance between two evaluated candidates so the 9–12 views look genuinely different.
fn diversity_distance(a: &FrameFeatures, b: &FrameFeatures) -> f64 {
    let ra = a.round_deg.to_radians();
    let rb = b.round_deg.to_radians();
    let d_round = (ra.sin() - rb.sin()).hypot(ra.cos() - rb.cos()) * 1.4;
    let d_eye = (a.eye_z_rel.max(0.05).ln() - b.eye_z_rel.max(0.05).ln()).abs() * 0.9;
    let d_vfov = (a.vfov - b.vfov).abs() / 24.0;
    let d_h = (a.subject_height - b.subject_height).abs() / 28.0;
    let d_x = (a.subject_x - b.subject_x).abs() / 26.0;
    let d_hz = (a.horizon_y - b.horizon_y).abs() / 26.0;
    let d_light = if a.light_preset != b.light_preset { 0.85 } else { 0.0 };
    (d_round * d_round
        + d_eye * d_eye
        + d_vfov * d_vfov
        + d_h * d_h
        + d_x * d_x
        + d_hz * d_hz
        + d_light * d_light)
        .sqrt()
}

/// Evaluates one frame of `scene` using `Renderer::new_with_cache`, falling back from `Fast` to `Full` if needed.
pub fn render_one_cached(
    gpu: &Device,
    cache: &mut Cache,
    scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    quality: &Quality,
    frame: u32,
) -> Result<Drawn, Error> {
    let film = Film { scene, time, folder };
    let intervals = load::frame_tick_intervals(scene, time, [frame]);
    let fallback = Quality {
        way: Way::Full,
        samples: quality.samples.clamp(1, 2),
        ..quality.clone()
    };
    let mut renderer = match rendom_render::with_moment_ticks(&intervals, || {
        Renderer::new_with_cache(gpu, film, quality, cache)
    }) {
        Ok(r) => r,
        Err(_) if quality.way == Way::Fast => {
            let film2 = Film { scene, time, folder };
            rendom_render::with_moment_ticks(&intervals, || {
                Renderer::new_with_cache(gpu, film2, &fallback, cache)
            })?
        }
        Err(e) => return Err(e),
    };
    renderer.remember(0);
    let started = renderer.start(frame)?;
    let drawn = renderer.finish(started)?;
    renderer.recycle(gpu, cache);
    Ok(drawn)
}

/// Extracts sRGB `[0..1]` pixels, `ids`, and `depth` from a rendered `Drawn` frame.
pub fn extract_drawn_buffers(drawn: &Drawn) -> Result<(u32, u32, Vec<f32>, Option<Vec<u32>>, Option<Vec<f32>>), Error> {
    let (w, h, rgb8) = rendom_sheet::canvas::image_to_srgb_rgb8_bytes(&drawn.picture)?;
    let rgb: Vec<f32> = rgb8.iter().map(|&b| f32::from(b) / 255.0).collect();
    let ids = drawn
        .frame
        .layer("ids")
        .and_then(|l| l.image().pixels().as_u32())
        .map(|s| s.to_vec());
    let depth = drawn
        .frame
        .layer("depth")
        .and_then(|l| l.image().pixels().as_f32())
        .map(|s| s.to_vec());
    Ok((w, h, rgb, ids, depth))
}

/// Projects 3D world polyline points into `0..100` screen points.
pub fn project_polyline(points: &[[f32; 3]], cam: &Camera, aspect: f32) -> Vec<[f64; 2]> {
    points
        .iter()
        .filter_map(|&p| {
            let ([sx, sy], _) = cam.screen(p, aspect)?;
            Some([f64::from(sx) * 100.0, f64::from(sy) * 100.0])
        })
        .collect()
}

/// Parameters for running `rendom compose find`.
pub struct FindRequest<'a> {
    pub scene_path: &'a Path,
    pub laid: &'a Laid,
    pub time: &'a FilmTime,
    pub shot_name: &'a str,
    pub subject: &'a str,
    pub frame: u32,
    pub end_frame: Option<u32>,
    pub mood: Mood,
    pub mode: SearchMode,
    pub count: usize,
    pub seed: u64,
    pub light_search: bool,
    pub quality_override: Option<&'a str>,
    pub samples_override: Option<u32>,
    pub move_objects: Vec<String>,
    pub skyline_world: Vec<[f32; 3]>,
    pub leading_world: Vec<[f32; 3]>,
    pub focus_world: Option<[f64; 3]>,
    pub taste: &'a TasteProfile,
    pub out_png: &'a Path,
}

/// Executes the full composition search and writes the numbered sheet + `.compose.json` sidecar.
pub fn run_find(req: &FindRequest<'_>) -> Result<(ComposeSession, Value), Error> {
    let t0 = Instant::now();
    let folder = req
        .scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut scene = req.laid.solved.scene.clone();
    let shot_idx = scene
        .shots
        .iter()
        .position(|s| s.name.as_str() == req.shot_name)
        .ok_or_else(|| {
            Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                format!("no shot \"{}\"", req.shot_name),
                "pass an existing shot name with --shot NAME",
            )
        })?;
    let tick = req.time.rate.frame_to_tick(i64::from(req.frame));
    let base_state = state_at(&scene, &req.time.strikes, tick)?;
    let base_cam = base_state.camera;
    let aspect = f64::from(scene.frame[0]) / f64::from(scene.frame[1].max(1));

    // Resolve subject boxes and IDs
    let subject_boxes = req.laid.boxes(req.subject);
    if subject_boxes.is_empty() && req.focus_world.is_none() {
        let known: Vec<&str> = scene.objects.iter().map(|o| o.name.as_str()).collect();
        let near = rendom_layout::nearest_names(req.subject, known, 5);
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no subject \"{}\"; nearest: {}", req.subject, near.join(", ")),
            "pass an object or group name with --subject NAME",
        ));
    }

    let id_to_name = id_names_for_scene(&scene, Some(req.laid));
    let subject_ids: BTreeSet<u32> = scene
        .objects
        .iter()
        .filter(|o| {
            o.name.as_str() == req.subject
                || req.laid.owner(o.name.as_str()) == req.subject
                || req
                    .laid
                    .solved
                    .group_members
                    .get(&Name::new(req.subject).unwrap_or_else(|_| o.name.clone()))
                    .is_some_and(|m| m.contains(&o.name))
        })
        .map(|o| o.id().0)
        .collect();
    let person_ids: BTreeSet<u32> = scene
        .objects
        .iter()
        .filter(|o| o.class == "person")
        .map(|o| o.id().0)
        .collect();
    let stage_ids: BTreeSet<u32> = scene
        .objects
        .iter()
        .filter(|o| o.class == "stage" || matches!(o.build, Build::Plane))
        .map(|o| o.id().0)
        .collect();
    let subject_is_person = subject_ids.iter().any(|id| person_ids.contains(id));

    let light_presets = build_light_presets(&scene, &base_cam, req.light_search, req.mood);
    let proposals = match req.mode {
        SearchMode::Camera => generate_camera_proposals(
            &scene,
            req.subject,
            &subject_boxes,
            &base_cam,
            aspect,
            req.mood,
            light_presets.len(),
            req.seed,
            req.focus_world,
        ),
        SearchMode::Move => generate_move_proposals(
            &scene,
            req.subject,
            &subject_boxes,
            &base_cam,
            aspect,
            req.mood,
            light_presets.len(),
            req.seed,
            req.focus_world,
        ),
        SearchMode::Arrange => generate_arrange_proposals(
            &scene,
            &base_cam,
            &req.move_objects,
            light_presets.len(),
            req.seed,
        ),
    };

    if proposals.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "compose.no_candidates",
            format!("could not generate valid camera candidates for \"{}\"", req.subject),
            "check subject size or pass --focus X,Y,Z",
        ));
    }

    // Fast search quality with Png16Small so Way::Fast writes full `ids` and `depth` layers!
    // Render directly at crisp 448px long edge so selected views blit straight onto the sheet
    // without paying a second render pass.
    let search_way = match req.quality_override {
        Some("clay") => Way::Clay,
        Some("raw") => Way::Raw,
        Some("draft" | "look" | "final") => Way::Full,
        _ => Way::Fast,
    };
    let search_quality = Quality {
        size: exact_aspect_size(scene.frame, 448),
        samples: req.samples_override.unwrap_or(2),
        half_size: BTreeSet::new(),
        denoise: false,
        file: FileFormat::Png16Small,
        way: search_way,
    };

    let gpu = Device::new(DeviceOptions::default()).map_err(rendom_render::error::of_card)?;
    let mut cache = Cache::new();
    let base_looks = scene.looks.clone();
    let base_objects = scene.objects.clone();
    let shot_from = scene.shots[shot_idx].from.clone();
    let shot_to = scene.shots[shot_idx].to.clone();

    // Evaluate proposals, grouped by light_idx to maximize cache locality.
    // On very heavy 4K scenes (> 0.7 s per candidate), adaptively cap evaluations so total time
    // stays comfortably under 60 s while still spanning all lighting presets and diverse angles.
    struct Evaluated {
        prop_idx: usize,
        report: FrameReport,
        features: FrameFeatures,
        image: rendom_image::Image,
        fitness: f64,
    }
    let mut order: Vec<usize> = (0..proposals.len()).collect();
    let lc = light_presets.len().max(1);
    order.sort_by_key(|&i| ((i / lc) / 3, proposals[i].light_idx, i));

    let mut evaluated: Vec<Evaluated> = Vec::with_capacity(proposals.len());
    let mut cur_light: Option<usize> = None;
    let mut first_err: Option<Error> = None;
    let mut eval_budget = proposals.len();
    let mut eval_done = 0usize;

    for idx in order {
        if eval_done >= eval_budget || t0.elapsed().as_secs_f64() > 46.0 {
            break;
        }
        let prop = &proposals[idx];
        if cur_light != Some(prop.light_idx) {
            apply_light_preset(&mut scene, &base_looks, &light_presets[prop.light_idx]);
            cur_light = Some(prop.light_idx);
        }
        // Apply object placements for Arrange mode
        if !prop.placements.is_empty() {
            scene.objects = base_objects.clone();
            for p in &prop.placements {
                if let Some(obj) = scene.objects.iter_mut().find(|o| o.name.as_str() == p.name) {
                    obj.at = [p.at[0] as f32, p.at[1] as f32, p.at[2] as f32];
                    obj.yaw = p.yaw;
                }
            }
        }
        // Set shot camera (single or start->end pair)
        if let (Some(end_cam), Some(end_f)) = (prop.end_camera, req.end_frame) {
            let end_tick = req.time.rate.frame_to_tick(i64::from(end_f));
            scene.shots[shot_idx].camera = vec![
                CameraKey {
                    at: When::tick(tick),
                    ease: Ease::Smooth,
                    corner: false,
                    camera: prop.camera,
                },
                CameraKey {
                    at: When::tick(end_tick),
                    ease: Ease::Smooth,
                    corner: false,
                    camera: end_cam,
                },
            ];
        } else {
            scene.shots[shot_idx].camera = vec![CameraKey {
                at: shot_from.clone(),
                ease: Ease::Line,
                corner: false,
                camera: prop.camera,
            }];
            let _ = &shot_to;
        }

        let eval_frame = |frame_i: u32, cam: Camera, scene_ref: &Scene, cache_ref: &mut Cache| -> Result<(FrameReport, rendom_image::Image), Error> {
            let drawn = render_one_cached(&gpu, cache_ref, scene_ref, req.time, folder, &search_quality, frame_i)?;
            let (w, h, rgb, ids, depth) = extract_drawn_buffers(&drawn)?;
            // Reject underground / wall-blocked / all-sky broken camera placements immediately
            let mut occluded = false;
            if let Some(d_buf) = &depth
                && !d_buf.is_empty()
            {
                let mut near_cnt = 0usize;
                let mut sky_cnt = 0usize;
                for &d in d_buf.iter().step_by(4) {
                    if d <= 0.001 {
                        sky_cnt += 1;
                    } else if d < 0.75 {
                        near_cnt += 1;
                    }
                }
                let tot = (d_buf.len() / 4).max(1) as f64;
                if near_cnt as f64 / tot > 0.30 || sky_cnt as f64 / tot > 0.88 {
                    occluded = true;
                }
                // For open vistas, reject frames where terrain/peaks clip into the top border
                if prop.wishes.is_none() && req.mode == SearchMode::Camera {
                    let top_rows = (h as usize / 20).max(2);
                    let mut top_solid = 0usize;
                    let mut top_tot = 0usize;
                    for y in 0..top_rows {
                        for x in (0..w as usize).step_by(2) {
                            let d = d_buf[y * w as usize + x];
                            if d > 0.001 {
                                top_solid += 1;
                            }
                            top_tot += 1;
                        }
                    }
                    if top_solid as f64 / top_tot.max(1) as f64 > 0.12 {
                        occluded = true;
                    }
                }
            }
            let asp = w as f32 / h.max(1) as f32;
            let focus_pt = req.focus_world.and_then(|fp| {
                let ([sx, sy], _) = cam.screen([fp[0] as f32, fp[1] as f32, fp[2] as f32], asp)?;
                Some([f64::from(sx) * 100.0, f64::from(sy) * 100.0])
            });
            let cur_boxes = if prop.placements.is_empty() {
                subject_boxes.clone()
            } else {
                scene_ref
                    .objects
                    .iter()
                    .filter(|o| subject_ids.contains(&o.id().0))
                    .map(object_world_box)
                    .collect()
            };
            let input = AnalyzeInput {
                width: w,
                height: h,
                rgb,
                ids,
                depth,
                id_to_name: id_to_name.clone(),
                subject_ids: subject_ids.clone(),
                subject_name: Some(req.subject.to_owned()),
                subject_world_boxes: cur_boxes,
                subject_facing_x: None,
                subject_is_person,
                person_ids: person_ids.clone(),
                stage_ids: stage_ids.clone(),
                camera: Some(cam),
                horizon_y: None,
                wish_ctx: None,
                skyline_screen: project_polyline(&req.skyline_world, &cam, asp),
                leading_line_screen: project_polyline(&req.leading_world, &cam, asp),
                focus_point: focus_pt,
                thresholds: Thresholds::default(),
            };
            let mut rep = analyze_frame(&input);
            if occluded {
                rep.features.hard_warnings += 2;
                rep.features.warnings += 2;
            }
            Ok((rep, drawn.picture))
        };

        let t_one = Instant::now();
        let (mut report, picture) = match eval_frame(req.frame, prop.camera, &scene, &mut cache) {
            Ok(r) => r,
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
                continue;
            }
        };
        eval_done += 1;
        // Measure warm candidate #2 time (candidate #1 pays one-time mesh/shader load)
        if eval_done == 2 {
            let warm_s = t_one.elapsed().as_secs_f64();
            if warm_s > 0.7 {
                let target_n = ((38.0 / warm_s).floor() as usize).clamp(req.count + 6, proposals.len());
                eval_budget = target_n;
            }
        }

        // For Move mode: also check midpoint and end frame so no dead moment slips through!
        if let (Some(end_cam), Some(end_f)) = (prop.end_camera, req.end_frame) {
            let mid_f = req.frame + (end_f.saturating_sub(req.frame)) / 2;
            let mid_tick = req.time.rate.frame_to_tick(i64::from(mid_f));
            let mid_cam = state_at(&scene, &req.time.strikes, mid_tick)
                .map(|s| s.camera)
                .unwrap_or(prop.camera);
            if let Ok((mid_rep, _)) = eval_frame(mid_f, mid_cam, &scene, &mut cache) {
                report.features.warnings += mid_rep.features.warnings;
                report.features.hard_warnings += mid_rep.features.hard_warnings;
            }
            if let Ok((end_rep, _)) = eval_frame(end_f, end_cam, &scene, &mut cache) {
                report.features.warnings += end_rep.features.warnings;
                report.features.hard_warnings += end_rep.features.hard_warnings;
            }
        }

        let lp = &light_presets[prop.light_idx];
        let mut feats = report.features.clone();
        feats.eye_z_rel = prop.eye_z_rel;
        feats.vfov = f64::from(prop.camera.vfov);
        feats.round_deg = prop.round_deg;
        feats.light_preset = lp.name.clone();
        feats.light_side = lp.side_score;
        feats.light_elevation = lp.elevation_deg;
        feats.light_warmth = lp.warmth;

        let fitness = search_fitness(&feats, req.mood);
        evaluated.push(Evaluated {
            prop_idx: idx,
            report,
            features: feats,
            image: picture,
            fitness,
        });
    }

    if evaluated.is_empty() {
        let detail = first_err
            .map(|e| format!("no candidate frames rendered cleanly (first error: {}: {})", e.code, e.message))
            .unwrap_or_else(|| "no candidate frames rendered cleanly".into());
        return Err(Error::new(
            Failure::Refused,
            "compose.no_candidates",
            detail,
            "verify scene renders with rendom frame --at ...",
        ));
    }

    // Filter out hard-broken frames first; relax gracefully only if fewer than count survive
    let clean_indices: Vec<usize> = (0..evaluated.len())
        .filter(|&i| evaluated[i].features.hard_warnings == 0)
        .collect();
    let pool: Vec<usize> = if clean_indices.len() >= req.count {
        clean_indices
    } else {
        let mut all: Vec<usize> = (0..evaluated.len()).collect();
        all.sort_by(|&a, &b| {
            evaluated[a]
                .features
                .hard_warnings
                .cmp(&evaluated[b].features.hard_warnings)
                .then_with(|| evaluated[b].fitness.total_cmp(&evaluated[a].fitness))
        });
        all
    };

    let pop_features: Vec<FrameFeatures> = pool.iter().map(|&i| evaluated[i].features.clone()).collect();
    let want = req.count.min(pool.len());
    let outsider_slots = if want >= 10 { 3 } else if want >= 6 { 2 } else { 1 };
    let main_slots = want.saturating_sub(outsider_slots);

    let mut chosen: Vec<(usize, bool)> = Vec::with_capacity(want);
    let mut used = vec![false; evaluated.len()];

    // Phase 1: taste-ordered + diverse selection for main_slots, then sort selected main_slots
    // descending by (fitness + taste) so #1, #2, #3 are genuinely the top diverse views in order!
    for slot in 0..main_slots {
        let mut best: Option<(usize, f64)> = None;
        for &ei in &pool {
            if used[ei] {
                continue;
            }
            let ev = &evaluated[ei];
            let taste_b = req.taste.order_bonus(&ev.features, &pop_features);
            let quality_term = ev.fitness + 0.55 * taste_b;
            let div_term = if slot == 0 {
                0.0
            } else {
                chosen
                    .iter()
                    .map(|&(ci, _)| diversity_distance(&ev.features, &evaluated[ci].features))
                    .fold(f64::INFINITY, f64::min)
            };
            let combined = if slot == 0 {
                quality_term
            } else {
                div_term * 0.72 + 0.65 * quality_term
            };
            if best.is_none_or(|(_, bs)| combined > bs) {
                best = Some((ei, combined));
            }
        }
        if let Some((ei, _)) = best {
            used[ei] = true;
            chosen.push((ei, false));
        }
    }
    chosen.sort_by(|&(a, _), &(b, _)| {
        let qa = evaluated[a].fitness + 0.55 * req.taste.order_bonus(&evaluated[a].features, &pop_features);
        let qb = evaluated[b].fitness + 0.55 * req.taste.order_bonus(&evaluated[b].features, &pop_features);
        qb.total_cmp(&qa)
    });

    // Phase 2: outsider slots — ignore taste bonus (even gently prefer opposite of taste rut) + maximize diversity!
    for _ in 0..outsider_slots {
        let mut best: Option<(usize, f64)> = None;
        for &ei in &pool {
            if used[ei] {
                continue;
            }
            let ev = &evaluated[ei];
            let taste_b = req.taste.order_bonus(&ev.features, &pop_features);
            let div_term = if chosen.is_empty() {
                1.0
            } else {
                chosen
                    .iter()
                    .map(|&(ci, _)| diversity_distance(&ev.features, &evaluated[ci].features))
                    .fold(f64::INFINITY, f64::min)
            };
            // Outsiders are valid views that deliberately explore away from the main cluster & taste bias
            let combined = div_term * 1.35 + 0.22 * ev.fitness - 0.18 * taste_b;
            if best.is_none_or(|(_, bs)| combined > bs) {
                best = Some((ei, combined));
            }
        }
        if let Some((ei, _)) = best {
            used[ei] = true;
            chosen.push((ei, true));
        }
    }

    // Render the author's own baseline camera as #0 beside the search finds!
    let mut sheet_tiles = Vec::with_capacity(chosen.len() + 1);
    let mut candidates = Vec::with_capacity(chosen.len() + 1);

    scene.looks = base_looks.clone();
    scene.objects = base_objects.clone();
    scene.shots[shot_idx].camera = vec![CameraKey {
        at: shot_from.clone(),
        ease: Ease::Line,
        corner: false,
        camera: base_cam,
    }];
    if let Ok(base_drawn) = render_one_cached(&gpu, &mut cache, &scene, req.time, folder, &search_quality, req.frame)
        && let Ok((bw, bh, brgb, bids, bdepth)) = extract_drawn_buffers(&base_drawn)
    {
        let basp = bw as f32 / bh.max(1) as f32;
        let b_rep = analyze_frame(&AnalyzeInput {
            width: bw,
            height: bh,
            rgb: brgb,
            ids: bids,
            depth: bdepth,
            id_to_name: id_to_name.clone(),
            subject_ids: subject_ids.clone(),
            subject_name: Some(req.subject.to_owned()),
            subject_world_boxes: subject_boxes.clone(),
            subject_facing_x: None,
            subject_is_person,
            person_ids: person_ids.clone(),
            stage_ids: stage_ids.clone(),
            camera: Some(base_cam),
            horizon_y: None,
            wish_ctx: None,
            skyline_screen: project_polyline(&req.skyline_world, &base_cam, basp),
            leading_line_screen: project_polyline(&req.leading_world, &base_cam, basp),
            focus_point: None,
            thresholds: Thresholds::default(),
        });
        let lp0 = &light_presets[0];
        let mut bfeats = b_rep.features.clone();
        bfeats.vfov = f64::from(base_cam.vfov);
        bfeats.light_preset = lp0.name.clone();
        let line1 = format!(
            "author camera  {:.0}deg  z {:.1}m  hz {:.0}",
            base_cam.vfov, base_cam.pos[2], bfeats.horizon_y
        );
        let line2 = format!(
            "light: scene  |  3-grey {:.0}/{:.0}/{:.0}%  rest {:.0}%",
            bfeats.dark_share * 100.0,
            bfeats.mid_share * 100.0,
            bfeats.light_share * 100.0,
            bfeats.rest_share * 100.0,
        );
        sheet_tiles.push(SearchTile {
            number: 0,
            image: base_drawn.picture,
            line1: line1.clone(),
            line2: line2.clone(),
            is_outsider: false,
            warnings: bfeats.warnings,
        });
        candidates.push(CandidateSpec {
            number: 0,
            mode: req.mode,
            camera: base_cam,
            end_camera: None,
            wishes: None,
            end_wishes: None,
            placements: Vec::new(),
            light: lp0.clone(),
            is_outsider: false,
            features: bfeats,
            warnings: b_rep.warnings.iter().map(|w| w.rule.clone()).collect(),
            summary_line: format!("{line1} | {line2}"),
        });
    }

    for (rank, &(ei, is_outsider)) in chosen.iter().enumerate() {
        let number = rank + 1;
        let ev = &evaluated[ei];
        let prop = &proposals[ev.prop_idx];
        let lp = &light_presets[prop.light_idx];
        let line1 = match &prop.wishes {
            Some(w) => format!(
                "{:.0}deg  eye {:.1}m  round {:+.0}  h {:.0}%  x {:.0}",
                w.vfov, w.eye_z, w.round, w.height, w.x
            ),
            None if req.mode == SearchMode::Arrange => format!(
                "set layout #{}  ({} moved)",
                number,
                prop.placements.len()
            ),
            None => format!(
                "{:.0}deg  z {:.0}m  az {:+.0}  hz {:.0}",
                prop.camera.vfov, prop.camera.pos[2], prop.round_deg, ev.features.horizon_y
            ),
        };
        let line2 = format!(
            "light: {}  |  3-grey {:.0}/{:.0}/{:.0}%  rest {:.0}%",
            lp.name,
            ev.features.dark_share * 100.0,
            ev.features.mid_share * 100.0,
            ev.features.light_share * 100.0,
            ev.features.rest_share * 100.0,
        );

        sheet_tiles.push(SearchTile {
            number,
            image: ev.image.clone(),
            line1: line1.clone(),
            line2: line2.clone(),
            is_outsider,
            warnings: ev.features.warnings,
        });

        candidates.push(CandidateSpec {
            number,
            mode: req.mode,
            camera: prop.camera,
            end_camera: prop.end_camera,
            wishes: prop.wishes.clone(),
            end_wishes: prop.end_wishes.clone(),
            placements: prop.placements.clone(),
            light: lp.clone(),
            is_outsider,
            features: ev.features.clone(),
            warnings: ev.report.warnings.iter().map(|w| w.rule.clone()).collect(),
            summary_line: format!("{line1} | {line2}"),
        });
    }

    let cols = if sheet_tiles.len() <= 9 { 3 } else { 4 };
    let thumb_w = if cols == 3 { 480 } else { 420 };
    let title = format!("COMPOSE FIND: {}  (mood: {})", req.subject, req.mood.name());
    let subtitle = format!(
        "{} evaluated -> {} diverse views ({} outsiders)  |  seed {}  |  {:.1} s",
        evaluated.len(),
        sheet_tiles.len(),
        outsider_slots,
        req.seed,
        t0.elapsed().as_secs_f64()
    );
    let sheet_img = render_search_sheet(&sheet_tiles, &title, &subtitle, cols, thumb_w)?;
    if let Some(parent) = req.out_png.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    write_sheet_png(&sheet_img, req.out_png)?;

    let session_path = session_path_for(req.out_png);
    let session = ComposeSession {
        schema: "rendom.compose_session/1".into(),
        scene: req.scene_path.to_string_lossy().replace('\\', "/"),
        shot: req.shot_name.to_owned(),
        subject: req.subject.to_owned(),
        mood: req.mood.name().to_owned(),
        mode: req.mode,
        seed: req.seed,
        frame: req.frame,
        end_frame: req.end_frame,
        light_search: req.light_search,
        sheet_png: req.out_png.to_string_lossy().replace('\\', "/"),
        candidates,
    };
    let session_json = serde_json::to_string_pretty(&session).expect("session serializes");
    std::fs::write(&session_path, session_json + "\n").map_err(|e| {
        Error::new(
            Failure::Engine,
            "compose.io",
            format!("cannot write session {}: {e}", session_path.display()),
            "check output directory permissions",
        )
    })?;

    let elapsed_s = t0.elapsed().as_secs_f64();
    log(
        "compose",
        format!(
            "evaluated {} views, kept {} ({} outsiders) in {:.1} s -> {}",
            evaluated.len(),
            session.candidates.len(),
            outsider_slots,
            elapsed_s,
            req.out_png.display()
        ),
    );

    let data = json!({
        "sheet": req.out_png.to_string_lossy().replace('\\', "/"),
        "session": session_path.to_string_lossy().replace('\\', "/"),
        "subject": req.subject,
        "shot": req.shot_name,
        "mood": req.mood.name(),
        "seed": req.seed,
        "evaluated": evaluated.len(),
        "kept": session.candidates.len(),
        "outsiders": outsider_slots,
        "elapsed_s": (elapsed_s * 10.0).round() / 10.0,
        "taste_choices_used": req.taste.choices,
        "views": session.candidates.iter().map(|c| json!({
            "number": c.number,
            "outsider": c.is_outsider,
            "light": c.light.name,
            "wishes": c.wishes,
            "warnings": c.warnings,
            "summary": c.summary_line,
        })).collect::<Vec<_>>(),
    });
    Ok((session, data))
}

/// Companion session JSON path beside a sheet PNG (`sheet.png` -> `sheet.compose.json`).
pub fn session_path_for(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if s.ends_with(".compose.json") {
        path.to_path_buf()
    } else if let Some(stem) = s.strip_suffix(".png") {
        PathBuf::from(format!("{stem}.compose.json"))
    } else {
        PathBuf::from(format!("{s}.compose.json"))
    }
}
