//! Planned human brush strokes painted directly into a 3D model's surface maps.
//!
//! Uses the same stroke kinematics (`synthesize_gesture`) and physical brush engine
//! (`paint_stroke_with_dynamics`) as 2D shot overpainting, projected seamlessly onto the
//! 3D surface across UV island seams via local tangent patches and a 3D spatial grid.

use crate::brush::{BrushDynamics, BrushKind, BrushStroke, StrokePoint, paint_stroke_with_dynamics};
use crate::canvas::{BlendMode, PaintCanvas};
use crate::colour::{jitter_colour, linear_to_srgb};
use crate::hand::Manner;
use crate::hand::kinematics::{GestureScale, GestureSpec, synthesize_gesture};
use crate::model_paint::{
    EMPTY_FACE, ModelSurface, SpatialGrid, compute_gutter, render_model_preview_rgba,
};
use crate::paper::PaperKind;
use crate::rng::Rng;
use crate::tile::write_rgba_png;
use rendom_core::math::{add, cross, dot, normalize, scale, sub};
use rendom_core::{Error, Failure};
use rendom_mesh::{Mesh, Paint, Part, Picture};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Directional flow bias for planned surface strokes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SurfaceFlow {
    /// Follow sharp ridges/crests via curvature gradient, and gentle contours across slopes.
    #[default]
    Auto,
    /// Wrap horizontally around the form's contours (ideal for dunes and stratified ledges).
    Contour,
    /// Sweep along steepest surface slope.
    Slope,
    /// Vertical strike lines along steep faces (ideal for monolith ribs and cliffs).
    Vertical,
}

impl SurfaceFlow {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "contour" | "horizontal" | "along" => Some(Self::Contour),
            "slope" | "down" => Some(Self::Slope),
            "vertical" | "strike" | "ribs" => Some(Self::Vertical),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Contour => "contour",
            Self::Slope => "slope",
            Self::Vertical => "vertical",
        }
    }
}

/// Optional focal anchor concentrating fine strokes and accents on a model.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelFocus {
    /// 3D point in model coordinates (metres).
    Point([f32; 3]),
    /// Named part or material inside the model.
    Part(String),
}

/// Configuration for planning and painting directional human strokes onto a 3D model.
#[derive(Debug, Clone)]
pub struct ModelStrokeConfig {
    pub manner: Manner,
    pub strokes: usize,
    pub loose: f32,
    pub light_dir: [f32; 3],
    pub flow: SurfaceFlow,
    pub focus: Option<ModelFocus>,
    /// Optional part/material name filter (paints only matching materials when set).
    pub part_filter: Option<String>,
    /// Optional explicit 3-tone linear RGB triad `[warm_lit, mid_body, cool_shadow]`.
    pub tones: [Option<[f32; 3]>; 3],
    pub atlas_size: u32,
    pub seed: u64,
}

impl Default for ModelStrokeConfig {
    fn default() -> Self {
        Self {
            manner: Manner::Gouache,
            strokes: 220,
            loose: 0.40,
            light_dir: normalize([-0.58, -0.52, 0.62]),
            flow: SurfaceFlow::Auto,
            focus: None,
            part_filter: None,
            tones: [None, None, None],
            atlas_size: 1024,
            seed: 901,
        }
    }
}

/// Per-material painted colour map and stroke coverage mask exported alongside the `.glb`.
#[derive(Debug, Clone)]
pub struct PaintedMaterialMaps {
    pub material_name: String,
    pub size: u32,
    pub colour_rgba: Vec<u8>,
    pub mask_rgba: Vec<u8>,
    pub strokes_placed: usize,
    pub by_scale: [usize; 3],
    pub coverage_fraction: f32,
}

/// Result of painting a 3D model with planned human strokes.
#[derive(Debug, Clone)]
pub struct ModelPaintResult {
    pub mesh: Mesh,
    /// When `--part` filtered to a single material, holds the focused before/after sub-mesh for preview framing.
    pub preview_pair: Option<(Mesh, Mesh)>,
    pub materials: Vec<PaintedMaterialMaps>,
    pub total_strokes: usize,
    pub by_scale: [usize; 3],
    pub coverage_fraction: f32,
}

/// Plans directional 3-scale strokes (big planes -> middle form -> fine focus/edge accents)
/// in 3 tones on a 3D model's own surface, renders them with the shared brush engine, and
/// returns the updated `Mesh` plus per-material colour maps and paint coverage masks.
pub fn paint_model_strokes(
    mesh_in: &Mesh,
    cfg: &ModelStrokeConfig,
) -> Result<ModelPaintResult, Error> {
    if mesh_in.materials.is_empty() || mesh_in.triangles.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "brush.empty_model",
            "model has no triangles or materials to paint",
            "pass a static .glb with at least one mesh primitive",
        ));
    }

    let filter_lc = cfg.part_filter.as_ref().map(|s| s.trim().to_ascii_lowercase());
    let mut target_mats: Vec<usize> = Vec::new();
    for (mi, mat) in mesh_in.materials.iter().enumerate() {
        let has_tris = mesh_in
            .parts
            .iter()
            .any(|p| p.material as usize == mi && p.count > 0);
        if !has_tris {
            continue;
        }
        if let Some(ref flt) = filter_lc {
            let mat_match = mat.name.to_ascii_lowercase().contains(flt);
            let node_match = mesh_in
                .parts
                .iter()
                .any(|p| p.material as usize == mi && p.node.to_ascii_lowercase().contains(flt));
            if !mat_match && !node_match {
                continue;
            }
        }
        target_mats.push(mi);
    }

    if target_mats.is_empty() {
        let avail: Vec<&str> = mesh_in.materials.iter().map(|m| m.name.as_str()).collect();
        return Err(Error::new(
            Failure::NotFound,
            "brush.unknown_part",
            format!(
                "no material or part matched {:?} (available: {})",
                cfg.part_filter,
                avail.join(", ")
            ),
            "omit --part to paint all materials, or pick one of the listed names",
        ));
    }

    let mut out_mesh = mesh_in.clone();
    let mut painted_mats = Vec::with_capacity(target_mats.len());
    let mut preview_pair: Option<(Mesh, Mesh)> = None;
    let mut total_strokes = 0usize;
    let mut total_by_scale = [0usize; 3];
    let mut cov_sum = 0.0f32;

    let per_mat_budget = (cfg.strokes / target_mats.len().max(1)).max(24);
    for (order_i, &mi) in target_mats.iter().enumerate() {
        let sub_mesh = extract_material_mesh(mesh_in, mi);
        let mat_seed = cfg
            .seed
            .wrapping_add((order_i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (sub_painted, maps) = paint_single_material(
            &sub_mesh,
            &mesh_in.materials[mi].name,
            cfg,
            per_mat_budget,
            mat_seed,
        )?;
        if cfg.part_filter.is_some() && target_mats.len() == 1 && mesh_in.materials.len() > 1 {
            preview_pair = Some((sub_mesh, sub_painted.clone()));
        }

        // Splice the newly baked colour, roughness, and normal pictures into `out_mesh` for `mi`.
        let pic_base = out_mesh.pictures.len() as u32;
        out_mesh.pictures.extend(sub_painted.pictures);
        let src_mat = &sub_painted.materials[0];
        let dst_mat = &mut out_mesh.materials[mi];
        dst_mat.colour = [1.0, 1.0, 1.0, dst_mat.colour[3]];
        dst_mat.colour_picture = src_mat.colour_picture.map(|mut p| {
            p.picture += pic_base;
            p
        });
        dst_mat.rough_picture = src_mat.rough_picture.map(|mut p| {
            p.picture += pic_base;
            p
        });
        dst_mat.normal_picture = src_mat.normal_picture.map(|(mut p, s)| {
            p.picture += pic_base;
            (p, s)
        });

        total_strokes += maps.strokes_placed;
        for k in 0..3 {
            total_by_scale[k] += maps.by_scale[k];
        }
        cov_sum += maps.coverage_fraction;
        painted_mats.push(maps);
    }

    let coverage_fraction = if painted_mats.is_empty() {
        0.0
    } else {
        cov_sum / painted_mats.len() as f32
    };

    Ok(ModelPaintResult {
        mesh: out_mesh,
        preview_pair,
        materials: painted_mats,
        total_strokes,
        by_scale: total_by_scale,
        coverage_fraction,
    })
}

/// Renders a 2×2 full-size proof sheet: BEFORE | AFTER at 0° (top) and turned by +90° (bottom).
pub fn write_model_before_after_90_png(
    path: &Path,
    before_mesh: &Mesh,
    after_mesh: &Mesh,
    panel_size: u32,
) -> Result<[u32; 2], Error> {
    let s = panel_size.clamp(256, 1024);
    let gap = 6u32;
    let out_w = s * 2 + gap;
    let out_h = s * 2 + gap;
    let mut out = vec![32u8; (out_w as usize) * (out_h as usize) * 4];
    for p in out.chunks_exact_mut(4) {
        p[3] = 255;
    }

    let b0 = render_model_preview_rgba(before_mesh, s, 28.0, 20.0);
    let a0 = render_model_preview_rgba(after_mesh, s, 28.0, 20.0);
    let b90 = render_model_preview_rgba(before_mesh, s, 118.0, 20.0);
    let a90 = render_model_preview_rgba(after_mesh, s, 118.0, 20.0);

    let panels = [(&b0, 0, 0), (&a0, s + gap, 0), (&b90, 0, s + gap), (&a90, s + gap, s + gap)];
    let row_bytes = (s as usize) * 4;
    for (img, x_off, y_off) in panels {
        for y in 0..s {
            let si = (y * s) as usize * 4;
            let di = ((y + y_off) * out_w + x_off) as usize * 4;
            out[di..di + row_bytes].copy_from_slice(&img[si..si + row_bytes]);
        }
    }
    write_rgba_png(path, out_w, out_h, &out)?;
    Ok([out_w, out_h])
}

/// Extracts a compact single-material sub-mesh with tight 3D bounds so each material gets
/// exact world-space stroke scaling and zero UV overlap with other materials.
fn extract_material_mesh(mesh: &Mesh, mat_idx: usize) -> Mesh {
    let mut corner_map: HashMap<u32, u32> = HashMap::new();
    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    let mut parts = Vec::new();

    for part in &mesh.parts {
        if part.material as usize != mat_idx || part.count == 0 {
            continue;
        }
        let first = triangles.len() as u32;
        let start = part.first as usize;
        let end = (start + part.count as usize).min(mesh.triangles.len());
        for ti in start..end {
            let tri = mesh.triangles[ti];
            let mapped = tri.map(|old_ci| {
                if let Some(&new_ci) = corner_map.get(&old_ci) {
                    new_ci
                } else {
                    let new_ci = corners.len() as u32;
                    corners.push(mesh.corners[old_ci as usize]);
                    corner_map.insert(old_ci, new_ci);
                    new_ci
                }
            });
            triangles.push(mapped);
        }
        parts.push(Part {
            first,
            count: triangles.len() as u32 - first,
            material: 0,
            node: part.node.clone(),
            cut: part.cut,
        });
    }

    let mut b_min = [f32::INFINITY; 3];
    let mut b_max = [f32::NEG_INFINITY; 3];
    for c in &corners {
        for k in 0..3 {
            b_min[k] = b_min[k].min(c.place[k]);
            b_max[k] = b_max[k].max(c.place[k]);
        }
    }
    if !b_min[0].is_finite() {
        b_min = [0.0; 3];
        b_max = [1.0; 3];
    }

    let mut mat = mesh.materials[mat_idx].clone();
    let mut pictures: Vec<Picture> = Vec::new();
    let mut pic_map: HashMap<u32, u32> = HashMap::new();
    let mut remap_paint = |opt: &mut Option<Paint>| {
        if let Some(p) = opt {
            let old = p.picture;
            if let Some(&new_i) = pic_map.get(&old) {
                p.picture = new_i;
            } else if let Some(pic) = mesh.pictures.get(old as usize) {
                let new_i = pictures.len() as u32;
                pictures.push(pic.clone());
                pic_map.insert(old, new_i);
                p.picture = new_i;
            }
        }
    };
    remap_paint(&mut mat.colour_picture);
    remap_paint(&mut mat.rough_picture);
    remap_paint(&mut mat.glow_picture);
    if let Some((ref mut op, _)) = mat.occlusion_picture {
        let old = op.picture;
        if let Some(&new_i) = pic_map.get(&old) {
            op.picture = new_i;
        } else if let Some(pic) = mesh.pictures.get(old as usize) {
            let new_i = pictures.len() as u32;
            pictures.push(pic.clone());
            pic_map.insert(old, new_i);
            op.picture = new_i;
        }
    }
    if let Some((ref mut np, _)) = mat.normal_picture {
        let old = np.picture;
        if let Some(&new_i) = pic_map.get(&old) {
            np.picture = new_i;
        } else if let Some(pic) = mesh.pictures.get(old as usize) {
            let new_i = pictures.len() as u32;
            pictures.push(pic.clone());
            pic_map.insert(old, new_i);
            np.picture = new_i;
        }
    }

    Mesh {
        corners,
        triangles,
        parts,
        materials: vec![mat],
        pictures,
        bounds: [b_min, b_max],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

fn paint_single_material(
    sub_mesh: &Mesh,
    mat_name: &str,
    cfg: &ModelStrokeConfig,
    budget: usize,
    seed: u64,
) -> Result<(Mesh, PaintedMaterialMaps), Error> {
    let atlas_size = cfg.atlas_size.clamp(512, 2048);
    let surf = ModelSurface::analyze(sub_mesh, atlas_size, seed)?;
    let len = (surf.size as usize) * (surf.size as usize);
    let grid = SpatialGrid::build(&surf.face, &surf.pos, surf.mesh.bounds, surf.diameter_m);

    let light = if dot(cfg.light_dir, cfg.light_dir) > 1e-6 {
        normalize(cfg.light_dir)
    } else {
        normalize([-0.58, -0.52, 0.62])
    };
    let loose = cfg.loose.clamp(0.0, 1.0);

    // Compute per-part diameters so smaller sub-parts receive proportionally finer strokes.
    let part_diam = compute_part_diameters(&surf);

    // Measure actual N·L and curvature ranges on this model so 3 tones and fine edge accents
    // separate cleanly across light plane, half tone, and shade plane.
    let stride = (surf.size / 256).clamp(2, 6) as usize;
    let mut valid_sites: Vec<usize> = Vec::new();
    for y in (0..surf.size as usize).step_by(stride) {
        for x in (0..surf.size as usize).step_by(stride) {
            let i = y * surf.size as usize + x;
            if surf.face[i] != EMPTY_FACE && surf.texel_area_m2[i] > 1e-10 {
                valid_sites.push(i);
            }
        }
    }
    let (mut ndl_min, mut ndl_max) = (1.0f32, -1.0f32);
    let mut k_scale = 0.08f32;
    for &idx in &valid_sites {
        let d = dot(surf.normal[idx], light);
        ndl_min = ndl_min.min(d);
        ndl_max = ndl_max.max(d);
        k_scale = k_scale.max(surf.curvature[idx].abs());
    }
    let ndl_span = (ndl_max - ndl_min).max(0.25);
    let k_norm_div = k_scale.clamp(0.08, 0.45);

    // Detect whether the model starts as one solid flat colour field (e.g. a garment/cloak)
    // vs a noisy photogrammetry scan. In BOTH cases, replace any noisy photo base with ONE clean,
    // quiet painted tone per geometric plane so strokes read unmistakably as paint!
    let is_solid_field = sub_mesh.materials[0].colour_picture.is_none();
    let tones = resolve_three_tones(&surf, cfg.manner, is_solid_field, cfg.tones);

    // Build a clean quiet underpainting coat per plane (light plane / half tone / shade plane)
    // and matte gouache roughness (0.86), stripping out high-frequency photo stains!
    let mut quiet_base = vec![tones[1]; len];
    let mut quiet_rough = vec![if cfg.manner == Manner::Gouache { 0.88f32 } else { 0.82 }; len];
    for i in 0..len {
        if surf.face[i] == EMPTY_FACE {
            continue;
        }
        let ndl_n = ((dot(surf.normal[i], light) - ndl_min) / ndl_span).clamp(0.0, 1.0);
        let cav = surf.cavity[i];
        let plane_col = if is_solid_field {
            // Cloak / single-field material: keep one unified colour field, subtle quiet fold darkening.
            let fold = (0.86 + 0.16 * ndl_n - 0.16 * cav).clamp(0.68, 1.06);
            [
                (tones[1][0] * fold).clamp(0.02, 0.96),
                (tones[1][1] * fold).clamp(0.02, 0.96),
                (tones[1][2] * fold).clamp(0.02, 0.96),
            ]
        } else {
            // Stone / rock: quiet underpainting stepping softly across light, half tone, and shade.
            let t_light = ((ndl_n - 0.52) / 0.22).clamp(0.0, 1.0);
            let t_shade = ((0.44 - ndl_n) / 0.22).clamp(0.0, 1.0).max((cav - 0.38).clamp(0.0, 1.0) * 0.7);
            let mut c = tones[1];
            for k in 0..3 {
                c[k] = c[k] * (1.0 - t_light * 0.45) + tones[0][k] * (t_light * 0.45);
                c[k] = c[k] * (1.0 - t_shade * 0.55) + tones[2][k] * (t_shade * 0.55);
            }
            c
        };
        quiet_base[i] = plane_col;
        quiet_rough[i] = if cfg.manner == Manner::Gouache { 0.88 } else { 0.82 };
    }

    // Resolve 3D focus point (explicit point, named part centre, or auto upper lit crest).
    let focus_pt = resolve_focus_point(&surf, &cfg.focus, light);
    let focus_rad = (surf.diameter_m * 0.40).max(0.05);

    let mut canvas = PaintCanvas::from_base(
        surf.size,
        surf.size,
        quiet_base,
        Some(quiet_rough),
        PaperKind::Rough,
        seed ^ 0x51A7,
    );
    canvas.layers.clear();
    let li = canvas.ensure_layer("hand_model");
    canvas.layers[li].blend = BlendMode::Over;

    let mut paint_mask = vec![0.0f32; len];

    if valid_sites.is_empty() {
        let mesh = surf.bake_to_mesh_with_base_normal(&canvas, 0.25)?;
        let maps = export_material_maps(&surf, &canvas, &paint_mask, mat_name, 0, [0; 3]);
        return Ok((mesh, maps));
    }

    // 3 scales with unmistakable gouache brushwork (matching painted bark/foliage hand):
    // Big plane carriers (28%) -> Middle sculptural chisel strokes (56%) -> Fine edge accents (16%).
    let n_big = ((budget as f32 * 0.28).round() as usize).max(6);
    let n_mid = ((budget as f32 * 0.56).round() as usize).max(12);
    let n_fine = budget.saturating_sub(n_big + n_mid).max(4);
    let rounds: [(usize, GestureScale, f32, f32, f32, f32); 3] = if cfg.flow == SurfaceFlow::Vertical && is_solid_field {
        // Cloak / draped folds: few long vertical strokes sweeping cleanly down the garment!
        [
            (n_big, GestureScale::Arm, 0.052, 0.088, 3.8, 5.6),
            (n_mid, GestureScale::Wrist, 0.026, 0.048, 4.2, 6.2),
            (n_fine, GestureScale::Fingers, 0.013, 0.024, 4.4, 6.5),
        ]
    } else if cfg.flow == SurfaceFlow::Vertical {
        // Vertical cliff ribs: bold vertical flat-chisel strokes!
        [
            (n_big, GestureScale::Arm, 0.072, 0.128, 2.8, 4.2),
            (n_mid, GestureScale::Wrist, 0.036, 0.068, 3.0, 4.6),
            (n_fine, GestureScale::Fingers, 0.016, 0.030, 3.0, 4.6),
        ]
    } else {
        // Boulders & angular rock: broad confident flat-chisel planes + sculptural mid strokes + edge accents!
        [
            (n_big, GestureScale::Arm, 0.078, 0.138, 2.5, 3.7),
            (n_mid, GestureScale::Wrist, 0.038, 0.072, 2.6, 4.0),
            (n_fine, GestureScale::Fingers, 0.017, 0.032, 2.6, 4.2),
        ]
    };

    let mut rng = Rng::new(seed);
    let mut by_scale = [0usize; 3];
    let mut total_placed = 0usize;

    for (ri, &(count, gscale, w_min, w_max, asp_min, asp_max)) in rounds.iter().enumerate() {
        // Build round-specific importance CDF over `valid_sites`:
        // - Round 0 (big): clear lit & shadow planes, leaving quiet breathing room away from focus
        // - Round 1 (mid): sunlit slopes, light-dark terminator, ridges, and focus zone
        // - Round 2 (fine): crisp sunlit convex ridges and focus accents (quiet elsewhere!)
        let mut cdf: Vec<(usize, f32)> = Vec::with_capacity(valid_sites.len());
        let mut acc = 0.0f32;
        for &idx in &valid_sites {
            let p = surf.pos[idx];
            let n = surf.normal[idx];
            let ndl_norm = ((dot(n, light) - ndl_min) / ndl_span).clamp(0.0, 1.0);
            let k = surf.curvature[idx];
            let cav = surf.cavity[idx];
            let d_foc = sub(p, focus_pt);
            let f_dist = dot(d_foc, d_foc).sqrt();
            let focus_w = (-((f_dist / focus_rad).powi(2))).exp();
            let area = surf.texel_area_m2[idx].sqrt();

            let weight = match ri {
                0 => {
                    // Big carrier planes: favour clear sunlit & cool shadow planes, quieter in mid-far zones.
                    let plane_clarity = ((ndl_norm - 0.5).abs() * 2.0 + 0.20).clamp(0.2, 1.3);
                    area * plane_clarity * (0.35 + 1.15 * focus_w)
                }
                1 => {
                    // Middle strokes: light side, light-dark border, curvature ribs, and focus; quiet far away.
                    let light_side = (0.35 + 0.95 * ndl_norm).clamp(0.25, 1.3);
                    let form_interest = (k.abs() * 1.9 + light_side * 0.65 + cav * 0.25).clamp(0.15, 2.4);
                    area * form_interest * (0.20 + 1.85 * focus_w)
                }
                _ => {
                    // Fine accents: strictly on exposed sunlit ridges/crests and sharp edges near focus!
                    // Never scatter isolated short rectangles onto flat shadow slopes.
                    let kn = (k / k_norm_div).clamp(-1.5, 1.5);
                    let lit_edge = (kn.max(0.0) * 1.4 * (ndl_norm + 0.15)).powf(1.3);
                    let sharp_cleft = ((-kn).max(0.0) * 0.9 * (1.0 - ndl_norm * 0.4)).powf(1.3);
                    let accent = lit_edge + sharp_cleft * 0.40;
                    if accent < 0.24 {
                        0.0
                    } else {
                        area * accent * 2.4 * (0.20 + 2.4 * focus_w)
                    }
                }
            };
            if weight > 1e-8 {
                acc += weight;
                cdf.push((idx, acc));
            }
        }
        if cdf.is_empty() || acc <= 1e-8 {
            continue;
        }

        // Balanced 3D Poisson spacing so open dunes and boulders both reach their target economy cleanly!
        let min_sep = surf.diameter_m * (w_min * 0.48);
        let min_sep_sq = min_sep * min_sep;
        let mut placed_pts: Vec<[f32; 3]> = Vec::with_capacity(count);
        let max_tries = count * 8;

        for attempt in 0..max_tries {
            if placed_pts.len() >= count {
                break;
            }
            let r_val = rng.next_f32() * acc;
            let pos_i = cdf.partition_point(|&(_, c)| c < r_val);
            let ci = cdf[pos_i.min(cdf.len() - 1)].0;

            let center = surf.pos[ci];
            if placed_pts.iter().any(|&q| {
                let d = sub(center, q);
                dot(d, d) < min_sep_sq
            }) {
                continue;
            }
            placed_pts.push(center);

            let n = surf.normal[ci];
            let p_idx = surf.part_idx[ci] as usize;
            let local_diam = part_diam.get(p_idx).copied().unwrap_or(surf.diameter_m);

            // Refine stroke width smoothly near focus (finer detail where the eye goes!).
            let d_foc = sub(center, focus_pt);
            let focus_w = (-((dot(d_foc, d_foc).sqrt() / focus_rad).powi(2))).exp();
            let focus_size_scale = 1.0 - 0.24 * focus_w;

            let width_m = local_diam * rng.range(w_min, w_max) * focus_size_scale;
            let len_m = width_m * rng.range(asp_min, asp_max);

            // Pick 3D stroke tangent from form & curvature gradient!
            let (t_dir, b_dir) = compute_surface_tangent(
                &surf,
                &grid,
                ci,
                cfg.flow,
                local_diam * 0.05,
                loose,
                &mut rng,
            );

            // Classify site into the 3 clear painted tone steps (light plane / half tone / shade plane)
            // — NEVER blending muddy photo scan colours back in!
            let ndl_norm = ((dot(n, light) - ndl_min) / ndl_span).clamp(0.0, 1.0);
            let k = surf.curvature[ci];
            let cav = surf.cavity[ci];
            let col = choose_stroke_tone(
                tones,
                cfg.manner,
                is_solid_field,
                ri,
                ndl_norm,
                k / k_norm_div,
                cav,
                loose,
                &mut rng,
            );

            // Walk a curved 5-point 3D geodesic guide along the surface tangent flow.
            let guide_2d = walk_local_tangent_guide(&surf, &grid, center, n, t_dir, b_dir, len_m);

            let stroke_seed = seed
                ^ ((ri as u64 + 1) << 40)
                ^ ((attempt as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

            // Stamp through the shared physical brush engine onto a local tangent patch and
            // project seamlessly across UV seams into the model's atlas via `SpatialGrid`!
            stamp_shared_brush_to_surface(
                &surf,
                &grid,
                &mut canvas,
                li,
                &mut paint_mask,
                center,
                n,
                t_dir,
                b_dir,
                &guide_2d,
                width_m,
                len_m,
                col,
                cfg.manner,
                gscale,
                ri,
                loose,
                stroke_seed,
            );

            by_scale[ri] += 1;
            total_placed += 1;
        }
    }

    // Turn down the photogrammetry scan's fine bump normal map to 25% so painted strokes & broad
    // forms lead instead of noisy scan relief!
    let painted_mesh = surf.bake_to_mesh_with_base_normal(&canvas, 0.25)?;
    let maps = export_material_maps(&surf, &canvas, &paint_mask, mat_name, total_placed, by_scale);
    Ok((painted_mesh, maps))
}

fn compute_part_diameters(surf: &ModelSurface) -> Vec<f32> {
    let n_parts = surf.mesh.parts.len().max(1);
    let mut mins = vec![[f32::INFINITY; 3]; n_parts];
    let mut maxs = vec![[f32::NEG_INFINITY; 3]; n_parts];
    for (i, &f) in surf.face.iter().enumerate() {
        if f == EMPTY_FACE {
            continue;
        }
        let pi = (surf.part_idx[i] as usize).min(n_parts - 1);
        let p = surf.pos[i];
        for k in 0..3 {
            mins[pi][k] = mins[pi][k].min(p[k]);
            maxs[pi][k] = maxs[pi][k].max(p[k]);
        }
    }
    (0..n_parts)
        .map(|pi| {
            if mins[pi][0].is_finite() {
                let s = sub(maxs[pi], mins[pi]);
                dot(s, s).sqrt().clamp(surf.diameter_m * 0.12, surf.diameter_m)
            } else {
                surf.diameter_m
            }
        })
        .collect()
}

fn resolve_three_tones(
    surf: &ModelSurface,
    manner: Manner,
    is_solid_field: bool,
    overrides: [Option<[f32; 3]>; 3],
) -> [[f32; 3]; 3] {
    if manner == Manner::Ink {
        let def = [
            [0.62, 0.60, 0.56],
            [0.22, 0.22, 0.23],
            [0.032, 0.032, 0.038],
        ];
        return [
            overrides[0].unwrap_or(def[0]),
            overrides[1].unwrap_or(def[1]),
            overrides[2].unwrap_or(def[2]),
        ];
    }

    let mut sum = [0.0f64; 3];
    let mut cnt = 0u64;
    for (i, &f) in surf.face.iter().enumerate() {
        if f != EMPTY_FACE {
            let c = surf.base_colour[i];
            sum[0] += c[0] as f64;
            sum[1] += c[1] as f64;
            sum[2] += c[2] as f64;
            cnt += 1;
        }
    }
    let avg = if cnt > 0 {
        [
            (sum[0] / cnt as f64) as f32,
            (sum[1] / cnt as f64) as f32,
            (sum[2] / cnt as f64) as f32,
        ]
    } else {
        [0.36, 0.34, 0.32]
    };

    if is_solid_field {
        // Single-field garment/cloak: keep ONE unified colour field across light/mid/fold shade!
        let warm_def = [
            (avg[0] * 1.24 + 0.025).clamp(0.05, 0.96),
            (avg[1] * 1.20 + 0.018).clamp(0.04, 0.92),
            (avg[2] * 1.12 + 0.008).clamp(0.02, 0.85),
        ];
        let mid_def = [
            avg[0].clamp(0.03, 0.90),
            avg[1].clamp(0.03, 0.88),
            avg[2].clamp(0.02, 0.85),
        ];
        let cool_def = [
            (avg[0] * 0.60).clamp(0.02, 0.65),
            (avg[1] * 0.56).clamp(0.018, 0.60),
            (avg[2] * 0.54).clamp(0.015, 0.55),
        ];
        return [
            overrides[0].unwrap_or(warm_def),
            overrides[1].unwrap_or(mid_def),
            overrides[2].unwrap_or(cool_def),
        ];
    }

    // Stone / earth gouache triad: clear decisive value separation (light plane / half tone / shade)
    // strictly inside ONE natural stone hue family — NO violet patches on brown stone!
    let lum = (0.2126 * avg[0] + 0.7152 * avg[1] + 0.0722 * avg[2]).max(0.08);
    // Normalize chroma gently so dark photo scans don't stay muddy-black in midtone.
    let mid_lift = (0.24 / lum).clamp(0.85, 1.85);
    let mid_def = [
        (avg[0] * mid_lift).clamp(0.08, 0.58),
        (avg[1] * mid_lift).clamp(0.08, 0.56),
        (avg[2] * mid_lift).clamp(0.07, 0.54),
    ];
    let warm_def = [
        (mid_def[0] * 1.58 + 0.075).clamp(0.22, 0.88),
        (mid_def[1] * 1.50 + 0.058).clamp(0.20, 0.84),
        (mid_def[2] * 1.32 + 0.035).clamp(0.15, 0.76),
    ];
    let is_brown_stone = avg[0] > avg[2] * 1.15;
    let cool_def = if is_brown_stone {
        // Warm/brown stone -> deep roasted umber-charcoal shade (zero purple/violet!).
        [
            (mid_def[0] * 0.34).clamp(0.028, 0.22),
            (mid_def[1] * 0.32).clamp(0.026, 0.20),
            (mid_def[2] * 0.34).clamp(0.025, 0.20),
        ]
    } else {
        // Cool grey limestone/granite -> deep slate-charcoal shade.
        [
            (mid_def[0] * 0.32).clamp(0.025, 0.20),
            (mid_def[1] * 0.35).clamp(0.028, 0.22),
            (mid_def[2] * 0.40).clamp(0.034, 0.26),
        ]
    };

    [
        overrides[0].unwrap_or(warm_def),
        overrides[1].unwrap_or(mid_def),
        overrides[2].unwrap_or(cool_def),
    ]
}

fn resolve_focus_point(
    surf: &ModelSurface,
    focus: &Option<ModelFocus>,
    light: [f32; 3],
) -> [f32; 3] {
    match focus {
        Some(ModelFocus::Point(p)) => *p,
        Some(ModelFocus::Part(name)) => {
            let needle = name.trim().to_ascii_lowercase();
            if let Some((_, centre)) = surf
                .part_centres
                .iter()
                .find(|(n, _)| n.contains(&needle))
            {
                return *centre;
            }
            let [b0, b1] = surf.mesh.bounds;
            scale(add(b0, b1), 0.5)
        }
        None => {
            // Auto-focus: upper sunlit sculptural ridge/crest.
            let mut best_i = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            let step = (surf.size as usize / 64).max(1);
            for y in (0..surf.size as usize).step_by(step) {
                for x in (0..surf.size as usize).step_by(step) {
                    let i = y * surf.size as usize + x;
                    if surf.face[i] == EMPTY_FACE {
                        continue;
                    }
                    let ndl = dot(surf.normal[i], light).max(0.0);
                    let score = 0.45 * surf.height_norm[i]
                        + 0.40 * ndl
                        + 0.45 * surf.curvature[i].max(0.0);
                    if score > best_score {
                        best_score = score;
                        best_i = i;
                    }
                }
            }
            if best_score.is_finite() {
                surf.pos[best_i]
            } else {
                let [b0, b1] = surf.mesh.bounds;
                scale(add(b0, b1), 0.5)
            }
        }
    }
}

fn compute_surface_tangent(
    surf: &ModelSurface,
    grid: &SpatialGrid,
    ci: usize,
    flow: SurfaceFlow,
    probe_r: f32,
    loose: f32,
    rng: &mut Rng,
) -> ([f32; 3], [f32; 3]) {
    let p = surf.pos[ci];
    let n = surf.normal[ci];
    let ref_v = if n[2].abs() < 0.88 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let contour = normalize(cross(ref_v, n));
    let slope = normalize(cross(n, contour));

    let base_t = match flow {
        SurfaceFlow::Contour => contour,
        SurfaceFlow::Slope | SurfaceFlow::Vertical => {
            if n[2].abs() < 0.88 {
                let v = sub([0.0, 0.0, 1.0], scale(n, n[2]));
                if dot(v, v) > 1e-4 { normalize(v) } else { slope }
            } else {
                contour
            }
        }
        SurfaceFlow::Auto => {
            // Estimate local 3D curvature gradient so strokes align along ridges, crests, and cracks!
            let k0 = surf.curvature[ci];
            let mut gx = 0.0f32;
            let mut gy = 0.0f32;
            let mut w_sum = 0.0f32;
            let min_p = [p[0] - probe_r, p[1] - probe_r, p[2] - probe_r];
            let max_p = [p[0] + probe_r, p[1] + probe_r, p[2] + probe_r];
            let mut visited = 0usize;
            grid.query_aabb(min_p, max_p, |idx| {
                if visited >= 64 {
                    return;
                }
                let d = sub(surf.pos[idx], p);
                let d2 = dot(d, d);
                if d2 < 1e-8 || d2 > probe_r * probe_r || dot(surf.normal[idx], n) < 0.5 {
                    return;
                }
                visited += 1;
                let dk = surf.curvature[idx] - k0;
                let u = dot(d, contour);
                let v = dot(d, slope);
                let w = 1.0 / (d2 + probe_r * probe_r * 0.15);
                gx += dk * u * w;
                gy += dk * v * w;
                w_sum += w;
            });
            let g_len = (gx * gx + gy * gy).sqrt();
            if w_sum > 0.0 && g_len > 1e-4 && k0.abs() > 0.07 {
                // Perpendicular to curvature gradient runs right ALONG the ridge/crest/cleft!
                let rx = -gy / g_len;
                let ry = gx / g_len;
                normalize(add(scale(contour, rx), scale(slope, ry)))
            } else {
                // Gentle sweeping contour with subtle diagonal lift on steep slopes.
                let tilt = if n[2] < 0.6 { 0.24 } else { 0.08 };
                normalize(add(contour, scale(slope, tilt)))
            }
        }
    };

    let base_b = normalize(cross(n, base_t));
    let ang_jit = rng.signed() * (0.06 + 0.18 * loose);
    let (sa, ca) = ang_jit.sin_cos();
    let t = normalize(add(scale(base_t, ca), scale(base_b, sa)));
    let b = normalize(cross(n, t));
    (t, b)
}

fn choose_stroke_tone(
    tones: [[f32; 3]; 3],
    manner: Manner,
    is_solid_field: bool,
    round: usize,
    ndl_norm: f32,
    kn: f32,
    cavity: f32,
    loose: f32,
    rng: &mut Rng,
) -> [f32; 3] {
    let [warm, mid, cool] = tones;
    let is_lit = ndl_norm > 0.58 || (kn > 0.32 && ndl_norm > 0.42);
    let is_shadow = ndl_norm < 0.38 || cavity > 0.42 || kn < -0.35;

    let mut tone = if is_lit {
        if round == 2 && kn > 0.30 && ndl_norm > 0.48 {
            // Crisp sunlit edge catch accent.
            let boost = if is_solid_field { 1.12 } else { 1.24 };
            [
                (warm[0] * boost + 0.04).clamp(0.0, 0.96),
                (warm[1] * boost + 0.03).clamp(0.0, 0.94),
                (warm[2] * boost + 0.02).clamp(0.0, 0.90),
            ]
        } else {
            warm
        }
    } else if is_shadow {
        if round == 2 && (cavity > 0.45 || kn < -0.35) {
            // Crisp dark crevice accent (rich dark umber/charcoal, never purple).
            [
                (cool[0] * 0.62).clamp(0.015, 0.32),
                (cool[1] * 0.62).clamp(0.015, 0.32),
                (cool[2] * 0.64).clamp(0.015, 0.34),
            ]
        } else {
            cool
        }
    } else {
        // Half-tone strokes gently vary between bright-mid and dark-mid so neighbouring chisel
        // strokes separate crisply like painted bark/foliage sheets!
        let step = if rng.next_f32() < 0.5 { 1.12 } else { 0.86 };
        [
            (mid[0] * step).clamp(0.03, 0.88),
            (mid[1] * step).clamp(0.03, 0.86),
            (mid[2] * step).clamp(0.03, 0.84),
        ]
    };

    let _ = manner;
    // Slight per-stroke hand-mixed pigment variation (tighter on single-field garments!).
    let val_var = if is_solid_field {
        rng.signed() * (0.045 + 0.035 * loose)
    } else {
        rng.signed() * (0.08 + 0.07 * loose)
    };
    let hue_var = if is_solid_field {
        rng.signed() * 0.018
    } else {
        rng.signed() * 0.035
    };
    tone = jitter_colour(tone, val_var, hue_var, rng.signed() * 0.015);
    tone
}

/// Walks a 5-point curved guide along the local 3D surface and returns local 2D tangent coords `(u_m, v_m)`.
fn walk_local_tangent_guide(
    surf: &ModelSurface,
    grid: &SpatialGrid,
    center: [f32; 3],
    n0: [f32; 3],
    t_dir: [f32; 3],
    b_dir: [f32; 3],
    len_m: f32,
) -> Vec<[f32; 2]> {
    let step_m = (len_m * 0.24).max(1e-4);
    let snap_r = step_m * 0.75;

    let walk = |dir_sign: f32| -> [[f32; 2]; 2] {
        let mut p = center;
        let mut n = n0;
        let mut t = scale(t_dir, dir_sign);
        let mut out = [[0.0f32; 2]; 2];
        for s in 0..2 {
            let probe = add(p, scale(t, step_m));
            // Find nearest surface texel to wrap naturally around curved shoulders.
            let mut best_d2 = snap_r * snap_r;
            let mut best_idx = None;
            let min_p = [probe[0] - snap_r, probe[1] - snap_r, probe[2] - snap_r];
            let max_p = [probe[0] + snap_r, probe[1] + snap_r, probe[2] + snap_r];
            let mut checked = 0usize;
            grid.query_aabb(min_p, max_p, |idx| {
                if checked >= 48 {
                    return;
                }
                if dot(surf.normal[idx], n) < 0.45 {
                    return;
                }
                let d = sub(surf.pos[idx], probe);
                let d2 = dot(d, d);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = Some(idx);
                }
                checked += 1;
            });
            if let Some(bi) = best_idx {
                p = surf.pos[bi];
                n = surf.normal[bi];
                let t_proj = sub(t, scale(n, dot(t, n)));
                if dot(t_proj, t_proj) > 1e-4 {
                    t = normalize(t_proj);
                }
            } else {
                p = probe;
            }
            let rel = sub(p, center);
            out[s] = [dot(rel, t_dir), dot(rel, b_dir)];
        }
        out
    };

    let back = walk(-1.0);
    let fwd = walk(1.0);
    vec![back[1], back[0], [0.0, 0.0], fwd[0], fwd[1]]
}

#[allow(clippy::too_many_arguments)]
fn stamp_shared_brush_to_surface(
    surf: &ModelSurface,
    grid: &SpatialGrid,
    canvas: &mut PaintCanvas,
    li: usize,
    paint_mask: &mut [f32],
    center: [f32; 3],
    n: [f32; 3],
    t_dir: [f32; 3],
    b_dir: [f32; 3],
    guide_2d: &[[f32; 2]],
    width_m: f32,
    len_m: f32,
    col: [f32; 3],
    manner: Manner,
    gscale: GestureScale,
    round: usize,
    loose: f32,
    stroke_seed: u64,
) {
    // Choose a compact patch resolution so stroke width is ~18..28 px inside the local brush canvas.
    let target_w_px = match round {
        0 => 24.0f32,
        1 => 20.0,
        _ => 14.0,
    };
    let px_per_m = (target_w_px / width_m.max(1e-4)).clamp(4.0, 20_000.0);

    let pad_m = width_m * 1.15;
    let mut u_min = -len_m * 0.55;
    let mut u_max = len_m * 0.55;
    let mut v_min = -width_m * 0.9;
    let mut v_max = width_m * 0.9;
    for &[u, v] in guide_2d {
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    u_min -= pad_m;
    u_max += pad_m;
    v_min -= pad_m;
    v_max += pad_m;

    let pw = (((u_max - u_min) * px_per_m).ceil() as u32).clamp(32, 192);
    let ph = (((v_max - v_min) * px_per_m).ceil() as u32).clamp(24, 128);
    let scale_u = (pw - 1) as f32 / (u_max - u_min).max(1e-5);
    let scale_v = (ph - 1) as f32 / (v_max - v_min).max(1e-5);
    let eff_px_per_m = scale_u.min(scale_v);
    let size_px = (width_m * eff_px_per_m).clamp(3.0, 38.0);

    let guide_px: Vec<[f32; 2]> = guide_2d
        .iter()
        .map(|&[u, v]| [(u - u_min) * eff_px_per_m, (v - v_min) * eff_px_per_m])
        .collect();

    let dryness = match (manner, round) {
        (Manner::Ink, 0) => 0.25 + 0.20 * loose,
        (Manner::Ink, 1) => 0.42 + 0.22 * loose,
        (Manner::Ink, _) => 0.18 + 0.15 * loose,
        (Manner::Gouache, 0) => 0.16 + 0.14 * loose,
        (Manner::Gouache, 1) => 0.24 + 0.18 * loose,
        (Manner::Gouache, _) => 0.12 + 0.12 * loose,
    };

    let pts = synthesize_gesture(&GestureSpec {
        guide: guide_px,
        manner,
        scale: gscale,
        loose,
        size_px,
        start_load: if round == 2 { 0.96 } else { 0.88 - 0.12 * loose },
        dryness,
        slant_rad: if manner == Manner::Gouache { 0.18 } else { 0.42 },
        turn_follow: manner.default_turn_follow(),
        overshoot: 0.18 + 0.22 * loose,
        seed: stroke_seed,
    });
    if pts.len() < 2 {
        return;
    }

    let stroke_pts: Vec<StrokePoint> = pts
        .iter()
        .map(|p| StrokePoint::with_kinematics(p.x, p.y, p.pressure, Some(p.speed), Some(p.angle_rad)))
        .collect();
    let brush_kind = match manner {
        Manner::Gouache => BrushKind::Gouache,
        Manner::Ink => BrushKind::Ink,
    };
    let amount = match (manner, round) {
        (Manner::Gouache, 0) => 0.92,
        (Manner::Gouache, 1) => 0.96,
        (Manner::Gouache, _) => 0.98,
        (Manner::Ink, 0) => 0.78,
        (Manner::Ink, 1) => 0.88,
        (Manner::Ink, _) => 0.95,
    };
    let wet = if manner == Manner::Gouache { 0.16 } else { 0.28 };

    let mut patch = PaintCanvas::new(pw, ph, PaperKind::Rough, stroke_seed, [128, 128, 128]);
    patch.layers.clear();
    let spec = BrushStroke {
        kind: brush_kind,
        colour: col,
        size_px,
        amount,
        wet,
        wild: (0.24 + 0.38 * loose).clamp(0.14, 0.72),
        pressure: 1.0,
        seed: stroke_seed,
        points: stroke_pts,
    };
    let mut dyn_cfg = BrushDynamics::for_kind(brush_kind, wet, spec.wild);
    dyn_cfg.turn_follow = 0.86;
    dyn_cfg.slant_lift = 0.86;
    dyn_cfg.uneven_load = (0.14 + 0.20 * loose).clamp(0.10, 0.36);
    dyn_cfg.split = (0.34 + dryness * 0.55).clamp(0.20, 0.85);
    dyn_cfg.wet_start = 0.22;
    dyn_cfg.ink_load = 1.08;
    paint_stroke_with_dynamics(&mut patch, "s", &spec, dyn_cfg);

    let Some(pl) = patch.layers.first() else {
        return;
    };

    // Project the painted local patch seamlessly onto all 3D atlas texels inside the stroke AABB!
    let reach = (u_max.abs().max(u_min.abs())).max(v_max.abs().max(v_min.abs())) + width_m * 0.6;
    let min_p = [center[0] - reach, center[1] - reach, center[2] - reach];
    let max_p = [center[0] + reach, center[1] + reach, center[2] + reach];
    let max_h = width_m * 1.15 + len_m * 0.22;

    let layer = &mut canvas.layers[li];
    let pw_f = (pw - 1) as f32;
    let ph_f = (ph - 1) as f32;
    let pw_u = pw as usize;

    grid.query_aabb(min_p, max_p, |idx| {
        let nt = surf.normal[idx];
        let ndot = dot(nt, n);
        if ndot < 0.24 {
            return;
        }
        let d = sub(surf.pos[idx], center);
        if dot(d, n).abs() > max_h {
            return;
        }
        let u = dot(d, t_dir);
        let v = dot(d, b_dir);
        let px = (u - u_min) * eff_px_per_m;
        let py = (v - v_min) * eff_px_per_m;
        if px < 0.0 || px >= pw_f || py < 0.0 || py >= ph_f {
            return;
        }
        let x0 = px.floor() as usize;
        let y0 = py.floor() as usize;
        let fx = px - x0 as f32;
        let fy = py - y0 as f32;
        let i00 = y0 * pw_u + x0;
        let i10 = i00 + 1;
        let i01 = i00 + pw_u;
        let i11 = i01 + 1;
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;

        let sa = pl.cover[i00] * w00 + pl.cover[i10] * w10 + pl.cover[i01] * w01 + pl.cover[i11] * w11;
        if sa <= 0.015 {
            return;
        }
        let norm_fade = ((ndot - 0.24) / 0.34).clamp(0.0, 1.0);
        let a = (sa * norm_fade).clamp(0.0, 1.0);
        if a <= 0.01 {
            return;
        }

        let sc = [
            pl.colour[i00][0] * w00 + pl.colour[i10][0] * w10 + pl.colour[i01][0] * w01 + pl.colour[i11][0] * w11,
            pl.colour[i00][1] * w00 + pl.colour[i10][1] * w10 + pl.colour[i01][1] * w01 + pl.colour[i11][1] * w11,
            pl.colour[i00][2] * w00 + pl.colour[i10][2] * w10 + pl.colour[i01][2] * w01 + pl.colour[i11][2] * w11,
        ];
        let sr = pl.roughness[i00] * w00 + pl.roughness[i10] * w10 + pl.roughness[i01] * w01 + pl.roughness[i11] * w11;
        let sh = pl.relief[i00] * w00 + pl.relief[i10] * w10 + pl.relief[i01] * w01 + pl.relief[i11] * w11;

        let prev_a = layer.cover[idx];
        let out_a = (a + prev_a * (1.0 - a)).clamp(0.0, 1.0);
        if out_a > 1e-5 {
            let prev_c = layer.colour[idx];
            layer.colour[idx] = [
                (sc[0] * a + prev_c[0] * prev_a * (1.0 - a)) / out_a,
                (sc[1] * a + prev_c[1] * prev_a * (1.0 - a)) / out_a,
                (sc[2] * a + prev_c[2] * prev_a * (1.0 - a)) / out_a,
            ];
            layer.alpha[idx] = out_a;
            layer.cover[idx] = out_a;
            layer.roughness[idx] = layer.roughness[idx] * (1.0 - a) + sr * a;
            layer.relief[idx] = (layer.relief[idx] + sh * a * 0.65).clamp(-0.004, 0.004);
        }
        paint_mask[idx] = (paint_mask[idx] + a * (1.0 - paint_mask[idx])).clamp(0.0, 1.0);
    });
}

fn export_material_maps(
    surf: &ModelSurface,
    canvas: &PaintCanvas,
    paint_mask: &[f32],
    mat_name: &str,
    strokes_placed: usize,
    by_scale: [usize; 3],
) -> PaintedMaterialMaps {
    let comp = canvas.composite();
    let size = surf.size;
    let len = (size as usize) * (size as usize);
    let padding = (size / 128).clamp(4, 16);
    let owners = compute_gutter(&surf.face, size, padding);

    let mut colour_rgba = vec![0u8; len * 4];
    let mut mask_rgba = vec![0u8; len * 4];
    let mut valid_cnt = 0u64;
    let mut cov_sum = 0.0f64;

    for i in 0..len {
        if surf.face[i] != EMPTY_FACE {
            valid_cnt += 1;
            cov_sum += paint_mask[i] as f64;
        }
        let src = owners[i];
        let o = i * 4;
        if src != EMPTY_FACE {
            let si = src as usize;
            let rgb = comp.display_rgb[si];
            colour_rgba[o] = linear_to_srgb(rgb[0]);
            colour_rgba[o + 1] = linear_to_srgb(rgb[1]);
            colour_rgba[o + 2] = linear_to_srgb(rgb[2]);
            colour_rgba[o + 3] = 255;

            let m = (paint_mask[si].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            mask_rgba[o] = m;
            mask_rgba[o + 1] = m;
            mask_rgba[o + 2] = m;
            mask_rgba[o + 3] = 255;
        } else {
            colour_rgba[o..o + 4].copy_from_slice(&[128, 128, 128, 255]);
            mask_rgba[o..o + 4].copy_from_slice(&[0, 0, 0, 255]);
        }
    }

    let coverage_fraction = if valid_cnt > 0 {
        (cov_sum / valid_cnt as f64) as f32
    } else {
        0.0
    };

    PaintedMaterialMaps {
        material_name: mat_name.to_owned(),
        size,
        colour_rgba,
        mask_rgba,
        strokes_placed,
        by_scale,
        coverage_fraction,
    }
}
