//! 3D model surface analysis, semantic `--where` place masks, UV-atlas painting with
//! multi-channel PBR output (`colour`, `roughness`, `normal` from physical `height`),
//! weathering/painterly recipes, non-destructive model stroke history/undo, and shaded 3D before/after previews.

use crate::brush::{BrushKind, BrushStroke, build_natural_path, paint_stroke};
use crate::canvas::{BlendMode, PaintCanvas, write_before_after_png};
use crate::colour::{jitter_colour, linear_to_srgb, parse_colour, srgb_to_linear};
use crate::paper::PaperKind;
use crate::rng::Rng;
use crate::stamp::{StampPlacement, load_stamp_pack, stamp_scatter};
use crate::tile::read_rgba_png;
use crate::watercolour::{WashCharge, simulate_wash};
use parry3d::math::Vector;
use parry3d::query::{Ray, RayCast};
use parry3d::shape::TriMesh;
use rayon::prelude::*;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_core::{Error, Failure};
use rendom_mesh::{Beyond, Corner, Mesh, Paint, Picture};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::Path;

pub const MODEL_PAINT_SCHEMA: &str = "rendom.paint.model/1";

/// Built-in semantic place keywords documented for agents.
pub const PLACE_WORDS: &[(&str, &str)] = &[
    ("all", "Entire model surface"),
    ("part:<name>", "Triangles belonging to a named part or material"),
    ("top / upper", "Upward-facing surfaces (+Z normal)"),
    ("bottom / under", "Downward-facing underside surfaces (-Z normal)"),
    ("side / sides", "Near-vertical side surfaces"),
    ("edges / wear", "Exposed convex edges and ridges (high positive curvature, low cavity)"),
    ("upper-edges", "Exposed convex edges facing upward"),
    ("cracks / cavities", "Concave crevices, recesses, and occluded joints"),
    ("under-ledges", "Surfaces shaded directly beneath an overhanging ledge"),
    ("rain / rain-runs", "Downward water-flow streaks starting from upper edges and ledges"),
    ("lit / facing-light", "Surfaces facing the key light direction"),
    ("shadow / shaded", "Surfaces turned away from the key light"),
    ("outline", "Grazing silhouette edges relative to the front camera view"),
    ("ground / low", "Lower surfaces near the bottom of the model (or height:0..0.3m)"),
    ("high", "Upper third of the model's height"),
    ("between:<a,b>", "Band running between two named parts or 3D points"),
    ("box:<x,y,w,h>", "Normalized 2D UV/canvas box or 3D metres box (x0,y0,z0,x1,y1,z1)"),
    ("line:<x0,y0;...>", "Band along a hand-drawn polyline"),
    ("mask:<file.png>", "External grayscale mask image"),
];

/// Built-in multi-stroke weathering & painterly recipes.
pub const RECIPES: &[(&str, &str)] = &[
    ("old", "Worn pale upper edges, dark grime in cracks, fine scratches, and subtle age stain"),
    ("dusty", "Soft powdery dust settling on upper faces and gathering in cavities"),
    ("wet", "Darkened damp sheen along upper faces and glossy downward rain streaks"),
    ("mossy", "Damp dark under-wash and scattered velvety moss tufts in cracks, low faces, and upper pockets"),
    ("rusty", "Pitted oxidized iron blooms in crevices and under ledges with rust rain streaks below"),
    ("sunbleached", "Dry chalky pale fading on upper and light-facing surfaces"),
    ("hand-painted", "Visible form-following gouache brushwork across the whole model enriching base colour and relief"),
];

/// One serializable painting operation applied to a 3D model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStrokeRecord {
    pub name: String,
    #[serde(default = "default_layer")]
    pub layer: String,
    #[serde(default)]
    pub by: Option<String>,
    pub where_expr: String,
    #[serde(default)]
    pub brush: Option<BrushKind>,
    #[serde(default)]
    pub stamp: Option<String>,
    #[serde(default)]
    pub colour: Option<String>,
    /// Feature size in metres (or fraction of model diameter if `size_is_fraction` is true).
    pub size_m: f32,
    #[serde(default = "default_amount")]
    pub amount: f32,
    #[serde(default = "default_wild")]
    pub wild: f32,
    #[serde(default = "default_wet")]
    pub wet: f32,
    #[serde(default)]
    pub blend: BlendMode,
    pub seed: u64,
    #[serde(default)]
    pub light_dir: Option<[f32; 3]>,
    /// When true, samples and enriches the model's existing base colour per stroke (used by `hand-painted`).
    #[serde(default)]
    pub follow_base_colour: bool,
}

fn default_layer() -> String {
    "paint".into()
}
fn default_amount() -> f32 {
    0.65
}
fn default_wild() -> f32 {
    0.45
}
fn default_wet() -> f32 {
    0.45
}

/// Non-destructive model paint sidecar (`<model>.paint.json`) supporting full undo & hi-res replay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPaintDoc {
    pub schema: String,
    pub source_glb: String,
    pub atlas_size: u32,
    pub paper: PaperKind,
    #[serde(default)]
    pub strokes: Vec<ModelStrokeRecord>,
}

impl ModelPaintDoc {
    pub fn new(source_glb: &str, atlas_size: u32) -> Self {
        Self {
            schema: MODEL_PAINT_SCHEMA.into(),
            source_glb: source_glb.to_owned(),
            atlas_size,
            paper: PaperKind::ColdPress,
            strokes: Vec::new(),
        }
    }

    pub fn read(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            Error::new(
                Failure::NotFound,
                "brush.model_doc_missing",
                format!("could not read {}: {e}", path.display()),
                "paint a stroke onto the model first",
            )
        })?;
        serde_json::from_str(&text).map_err(|e| {
            Error::new(
                Failure::Usage,
                "brush.model_doc_invalid",
                format!("invalid model paint log {}: {e}", path.display()),
                "check JSON syntax",
            )
        })
    }

    pub fn write(&self, path: &Path) -> Result<(), Error> {
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| {
            Error::new(
                Failure::Engine,
                "brush.model_doc_json",
                format!("failed to serialize model paint log: {e}"),
                "check document fields",
            )
        })?;
        crate::save_bytes(path, &bytes)
    }

    pub fn next_name(&self, prefix: &str) -> String {
        let mut i = self.strokes.len() + 1;
        loop {
            let cand = format!("{prefix}_{i:03}");
            if !self.strokes.iter().any(|s| s.name == cand) {
                return cand;
            }
            i += 1;
        }
    }

    pub fn undo_by_name(&mut self, name: &str) -> usize {
        let before = self.strokes.len();
        self.strokes.retain(|s| s.name != name);
        before - self.strokes.len()
    }

    pub fn undo_by_author(&mut self, author: &str) -> usize {
        let before = self.strokes.len();
        self.strokes.retain(|s| s.by.as_deref() != Some(author));
        before - self.strokes.len()
    }

    pub fn undo_last(&mut self, n: usize) -> usize {
        let rem = n.min(self.strokes.len());
        self.strokes.truncate(self.strokes.len() - rem);
        rem
    }
}

/// Precomputed per-texel 3D geometry & semantic surface properties on a model's UV atlas.
pub struct ModelSurface {
    pub mesh: Mesh,
    pub size: u32,
    pub diameter_m: f32,
    pub px_per_m: f32,
    pub face: Vec<u32>,
    pub part_idx: Vec<u16>,
    pub pos: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    pub curvature: Vec<f32>,
    pub cavity: Vec<f32>,
    pub under_ledge: Vec<f32>,
    pub rain: Vec<f32>,
    pub height_norm: Vec<f32>,
    pub flow_uv: Vec<[f32; 2]>,
    pub base_colour: Vec<[f32; 3]>,
    pub base_roughness: Vec<f32>,
    pub base_metal: Vec<f32>,
    pub base_normal: Vec<[f32; 3]>,
    pub part_centres: Vec<(String, [f32; 3])>,
}

const EMPTY_FACE: u32 = u32::MAX;

impl ModelSurface {
    /// Loads a static `.glb`, ensures valid unique UVs (unwrapping automatically if needed),
    /// and computes per-texel normals, curvature, ambient cavity, overhangs, rain runs, and form flow!
    pub fn analyze(mesh_in: &Mesh, atlas_size: u32, seed: u64) -> Result<Self, Error> {
        let size = atlas_size.clamp(256, 4096);
        let audit = rendom_model::check(mesh_in, size);
        let mesh = if audit.uv_faces != audit.triangles
            || (audit.uv_overlap_pairs != 0 && mesh_in.pictures.is_empty())
            || audit.uv_outside_faces != 0
        {
            let tmp_dir = tempfile::tempdir().map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "brush.unwrap_tmp",
                    format!("tempdir failed: {e}"),
                    "check temp folder permissions",
                )
            })?;
            let mut bare = mesh_in.clone();
            bare.pictures.clear();
            for m in &mut bare.materials {
                m.colour_picture = None;
                m.rough_picture = None;
                m.normal_picture = None;
                m.occlusion_picture = None;
                m.glow_picture = None;
            }
            let (unwrapped, _) = rendom_model::unwrap(
                &bare,
                size,
                (size / 128).clamp(4, 16),
                &tmp_dir.path().join("uv.png"),
            )?;
            unwrapped
        } else {
            mesh_in.clone()
        };

        let [b_min, b_max] = mesh.bounds;
        let span = sub(b_max, b_min);
        let diameter_m = dot(span, span).sqrt().max(0.05);
        let z_min = b_min[2];
        let z_span = span[2].max(1e-4);

        // Map each triangle to its part index & material index.
        let mut tri_part = vec![0u16; mesh.triangles.len()];
        let mut tri_mat = vec![0usize; mesh.triangles.len()];
        let mut part_centres = Vec::with_capacity(mesh.parts.len());
        for (pi, part) in mesh.parts.iter().enumerate() {
            let start = part.first as usize;
            let end = (start + part.count as usize).min(mesh.triangles.len());
            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for ti in start..end {
                tri_part[ti] = pi as u16;
                tri_mat[ti] = part.material as usize;
                let tri = mesh.triangles[ti];
                for &ci in &tri {
                    let p = mesh.corners[ci as usize].place;
                    sum = add(sum, p);
                    cnt += 1.0;
                }
            }
            let centre = if cnt > 0.0 { scale(sum, 1.0 / cnt) } else { [0.0; 3] };
            part_centres.push((part.node.to_ascii_lowercase(), centre));
        }

        // Compute discrete per-vertex signed mean curvature from neighbour normals & positions!
        // Positive = convex ridge/edge; negative = concave crack/crevice.
        let v_curv = compute_vertex_curvature(&mesh, diameter_m);

        // Estimate average texels per metre across triangles so `--size 0.03m` maps accurately to UV pixels!
        let mut sum_uv_len = 0.0f64;
        let mut sum_3d_len = 0.0f64;
        for tri in &mesh.triangles {
            let c = tri.map(|i| mesh.corners[i as usize]);
            for e in [(0, 1), (1, 2), (2, 0)] {
                let d3 = sub(c[e.1].place, c[e.0].place);
                let l3 = dot(d3, d3).sqrt();
                let du = (c[e.1].uv[0] - c[e.0].uv[0]) * size as f32;
                let dv = (c[e.1].uv[1] - c[e.0].uv[1]) * size as f32;
                let luv = (du * du + dv * dv).sqrt();
                if l3 > 1e-6 && luv > 1e-4 {
                    sum_3d_len += l3 as f64;
                    sum_uv_len += luv as f64;
                }
            }
        }
        let px_per_m = if sum_3d_len > 1e-6 {
            (sum_uv_len / sum_3d_len) as f32
        } else {
            size as f32 / diameter_m
        };

        // Rasterize every triangle into the UV atlas.
        let len = (size as usize) * (size as usize);
        let mut face = vec![EMPTY_FACE; len];
        let mut bary = vec![[0.0f32; 3]; len];
        let mut tri_flow = vec![[1.0f32, 0.0]; mesh.triangles.len()];

        for (ti, tri) in mesh.triangles.iter().enumerate() {
            let c = tri.map(|i| mesh.corners[i as usize]);
            // Compute form-following 2D UV flow direction from 3D surface tangent (horizontal contour around form!).
            let n_avg = normalize(add(add(c[0].normal, c[1].normal), c[2].normal));
            let contour_3d = if n_avg[2].abs() < 0.88 {
                normalize(cross([0.0, 0.0, 1.0], n_avg))
            } else {
                normalize(cross([1.0, 0.0, 0.0], n_avg))
            };
            tri_flow[ti] = project_3d_dir_to_uv(c, contour_3d);

            let uv_pts = c.map(|corner| [corner.uv[0] * size as f32, corner.uv[1] * size as f32]);
            raster_uv_tri(size, uv_pts, |idx, w| {
                face[idx] = ti as u32;
                bary[idx] = w;
            });
        }

        // Build parry3d TriMesh BVH for fast parallel ambient cavity & under-ledge raycasts.
        let verts: Vec<Vector> = mesh
            .corners
            .iter()
            .map(|c| Vector::from_array(c.place))
            .collect();
        let trimesh = TriMesh::new(verts, mesh.triangles.clone()).map_err(|e| {
            Error::new(
                Failure::Refused,
                "brush.mesh_bvh",
                format!("could not build triangle BVH: {e}"),
                "repair degenerate triangles with rendom model check",
            )
        })?;
        let ao_radius = (diameter_m * 0.16).clamp(0.02, 1.5);
        let ledge_radius = (diameter_m * 0.30).clamp(0.05, 3.0);

        // Compute per-texel geometry, base PBR channels, curvature, cavity, and under-ledge in parallel!
        let mut part_idx = vec![0u16; len];
        let mut pos = vec![[0.0f32; 3]; len];
        let mut normal = vec![[0.0f32, 0.0, 1.0]; len];
        let mut curvature = vec![0.0f32; len];
        let mut cavity = vec![0.0f32; len];
        let mut under_ledge = vec![0.0f32; len];
        let mut height_norm = vec![0.0f32; len];
        let mut flow_uv = vec![[1.0f32, 0.0]; len];
        let mut base_colour = vec![[0.5f32; 3]; len];
        let mut base_roughness = vec![0.75f32; len];
        let mut base_metal = vec![0.0f32; len];
        let mut base_normal = vec![[0.0f32, 0.0, 1.0]; len];

        let w = size as usize;
        // Pack outputs row-by-row cleanly in parallel.
        let row_data: Vec<_> = (0..w)
            .into_par_iter()
            .map(|y| {
                let mut r_part = vec![0u16; w];
                let mut r_pos = vec![[0.0f32; 3]; w];
                let mut r_norm = vec![[0.0f32, 0.0, 1.0]; w];
                let mut r_curv = vec![0.0f32; w];
                let mut r_cav = vec![0.0f32; w];
                let mut r_ledge = vec![0.0f32; w];
                let mut r_h = vec![0.0f32; w];
                let mut r_flow = vec![[1.0f32, 0.0]; w];
                let mut r_col = vec![[0.5f32; 3]; w];
                let mut r_rough = vec![0.75f32; w];
                let mut r_metal = vec![0.0f32; w];
                let mut r_tnorm = vec![[0.0f32, 0.0, 1.0]; w];

                for x in 0..w {
                    let i = y * w + x;
                    let f = face[i];
                    if f == EMPTY_FACE {
                        continue;
                    }
                    let fi = f as usize;
                    let tri = mesh.triangles[fi];
                    let c = tri.map(|ci| mesh.corners[ci as usize]);
                    let bw = bary[i];

                    let p: Vec3 = std::array::from_fn(|k| dot(c.map(|v| v.place[k]), bw));
                    let raw_n: Vec3 = std::array::from_fn(|k| dot(c.map(|v| v.normal[k]), bw));
                    let n = if dot(raw_n, raw_n) > 1e-12 {
                        normalize(raw_n)
                    } else {
                        normalize(cross(sub(c[1].place, c[0].place), sub(c[2].place, c[0].place)))
                    };
                    let uv = [
                        dot(c.map(|v| v.uv[0]), bw),
                        dot(c.map(|v| v.uv[1]), bw),
                    ];
                    let curv = dot(tri.map(|ci| v_curv[ci as usize]), bw);

                    // Sample existing PBR material textures cleanly so untouched texels stay faithful!
                    let mat = &mesh.materials[tri_mat[fi]];
                    let vcol: [f32; 3] = std::array::from_fn(|k| dot(c.map(|v| v.colour[k]), bw));
                    let tex_col = mat.colour_picture.map_or([1.0; 3], |tp| {
                        sample_mesh_pic(&mesh.pictures[tp.picture as usize], tp, uv, false)
                    });
                    r_col[x] = [
                        (tex_col[0] * mat.colour[0] * vcol[0]).clamp(0.0, 1.0),
                        (tex_col[1] * mat.colour[1] * vcol[1]).clamp(0.0, 1.0),
                        (tex_col[2] * mat.colour[2] * vcol[2]).clamp(0.0, 1.0),
                    ];
                    let (rm_g, rm_b) = mat.rough_picture.map_or((1.0, 1.0), |tp| {
                        let s = sample_mesh_pic(&mesh.pictures[tp.picture as usize], tp, uv, true);
                        (s[1], s[2])
                    });
                    r_rough[x] = (mat.rough * rm_g).clamp(0.04, 1.0);
                    r_metal[x] = (mat.metal * rm_b).clamp(0.0, 1.0);
                    r_tnorm[x] = mat.normal_picture.map_or([0.0, 0.0, 1.0], |(tp, sc)| {
                        let s = sample_mesh_pic(&mesh.pictures[tp.picture as usize], tp, uv, true);
                        let nx = (s[0] * 2.0 - 1.0) * sc;
                        let ny = (s[1] * 2.0 - 1.0) * sc;
                        let nz = (s[2] * 2.0 - 1.0).max(0.05);
                        normalize([nx, ny, nz])
                    });

                    // Fast 6-ray hemisphere cavity + 2-ray upward overhang check (skip raycast on odd pixels? No, 6 rays is super fast!).
                    let (cav, ledge) = probe_cavity_and_ledge(&trimesh, p, n, ao_radius, ledge_radius);

                    r_part[x] = tri_part[fi];
                    r_pos[x] = p;
                    r_norm[x] = n;
                    r_curv[x] = curv;
                    r_cav[x] = cav;
                    r_ledge[x] = ledge;
                    r_h[x] = ((p[2] - z_min) / z_span).clamp(0.0, 1.0);
                    r_flow[x] = tri_flow[fi];
                }
                (r_part, r_pos, r_norm, r_curv, r_cav, r_ledge, r_h, r_flow, r_col, r_rough, r_metal, r_tnorm)
            })
            .collect();

        for (y, (rp, rpos, rn, rc, rcav, rledge, rh, rfl, rcol, rr, rm, rtn)) in row_data.into_iter().enumerate() {
            let off = y * w;
            part_idx[off..off + w].copy_from_slice(&rp);
            pos[off..off + w].copy_from_slice(&rpos);
            normal[off..off + w].copy_from_slice(&rn);
            curvature[off..off + w].copy_from_slice(&rc);
            cavity[off..off + w].copy_from_slice(&rcav);
            under_ledge[off..off + w].copy_from_slice(&rledge);
            height_norm[off..off + w].copy_from_slice(&rh);
            flow_uv[off..off + w].copy_from_slice(&rfl);
            base_colour[off..off + w].copy_from_slice(&rcol);
            base_roughness[off..off + w].copy_from_slice(&rr);
            base_metal[off..off + w].copy_from_slice(&rm);
            base_normal[off..off + w].copy_from_slice(&rtn);
        }

        // Compute downward rain-run streaks: vertical columns in 3D space seeded from upper ledges & convex tops!
        let rain = compute_rain_runs(size, &face, &pos, &normal, &curvature, &height_norm, diameter_m, seed);

        Ok(Self {
            mesh,
            size,
            diameter_m,
            px_per_m,
            face,
            part_idx,
            pos,
            normal,
            curvature,
            cavity,
            under_ledge,
            rain,
            height_norm,
            flow_uv,
            base_colour,
            base_roughness,
            base_metal,
            base_normal,
            part_centres,
        })
    }

    /// Evaluates a composable semantic `--where` expression into a strict `[0, 1]` mask over the atlas.
    ///
    /// Supports `,` (union), `+` (intersection), `!` (negation), and all documented place words.
    pub fn evaluate_place(&self, expr: &str, light_dir_opt: Option<[f32; 3]>) -> Result<Vec<f32>, Error> {
        let len = (self.size as usize) * (self.size as usize);
        let light_dir = normalize(light_dir_opt.unwrap_or([0.55, -0.48, 0.68]));
        let mut union_mask = vec![0.0f32; len];

        let union_parts: Vec<&str> = expr.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        if union_parts.is_empty() {
            return Err(Error::new(
                Failure::Usage,
                "brush.empty_where",
                "empty --where place expression",
                "use a place word like all, edges, upper-edges, cracks, under-ledges, rain-runs, lit, ground",
            ));
        }

        for clause in union_parts {
            let mut inter = vec![1.0f32; len];
            for raw_term in clause.split('+').map(str::trim).filter(|s| !s.is_empty()) {
                let (neg, term) = match raw_term.strip_prefix('!') {
                    Some(rest) => (true, rest.trim()),
                    None => (false, raw_term),
                };
                let m = self.evaluate_atom(term, light_dir)?;
                for i in 0..len {
                    if self.face[i] == EMPTY_FACE {
                        inter[i] = 0.0;
                    } else {
                        let v = if neg { 1.0 - m[i] } else { m[i] };
                        inter[i] = inter[i].min(v);
                    }
                }
            }
            for i in 0..len {
                union_mask[i] = union_mask[i].max(inter[i]);
            }
        }
        // Strict containment: hard zero outside valid faces or below tiny noise threshold.
        for i in 0..len {
            if self.face[i] == EMPTY_FACE || union_mask[i] < 0.02 {
                union_mask[i] = 0.0;
            }
        }
        Ok(union_mask)
    }

    fn evaluate_atom(&self, raw: &str, light_dir: [f32; 3]) -> Result<Vec<f32>, Error> {
        let len = (self.size as usize) * (self.size as usize);
        let key = raw.trim().to_ascii_lowercase().replace('_', "-");
        let mut mask = vec![0.0f32; len];

        if let Some(part_q) = key.strip_prefix("part:") {
            let q = part_q.trim();
            let matching: Vec<bool> = self
                .mesh
                .parts
                .iter()
                .map(|p| {
                    let pn = p.node.to_ascii_lowercase();
                    let mn = self.mesh.materials[p.material as usize]
                        .name
                        .to_ascii_lowercase();
                    pn.contains(q) || mn.contains(q)
                })
                .collect();
            if !matching.iter().any(|&b| b) {
                let names: Vec<&str> = self.mesh.parts.iter().map(|p| p.node.as_str()).collect();
                return Err(Error::new(
                    Failure::NotFound,
                    "brush.unknown_part",
                    format!("no part matching '{q}'; available: {}", names.join(", ")),
                    "check part names or use --where all",
                ));
            }
            for i in 0..len {
                if self.face[i] != EMPTY_FACE && matching[self.part_idx[i] as usize] {
                    mask[i] = 1.0;
                }
            }
            return Ok(mask);
        }

        if let Some(spec) = key.strip_prefix("height:") {
            let (lo, hi) = parse_height_range(spec, self.mesh.bounds)?;
            for i in 0..len {
                if self.face[i] == EMPTY_FACE {
                    continue;
                }
                let z = self.pos[i][2] - self.mesh.bounds[0][2];
                let feather = ((hi - lo) * 0.12).max(0.01);
                let in_lo = ((z - (lo - feather)) / feather).clamp(0.0, 1.0);
                let in_hi = (((hi + feather) - z) / feather).clamp(0.0, 1.0);
                mask[i] = in_lo.min(in_hi);
            }
            return Ok(mask);
        }

        if let Some(spec) = key.strip_prefix("between:") {
            let (a, b) = self.parse_between_points(spec)?;
            let ab = sub(b, a);
            let ab_len = dot(ab, ab).sqrt().max(1e-4);
            let radius = (self.diameter_m * 0.18).max(0.04);
            for i in 0..len {
                if self.face[i] == EMPTY_FACE {
                    continue;
                }
                let ap = sub(self.pos[i], a);
                let t = (dot(ap, ab) / (ab_len * ab_len)).clamp(0.0, 1.0);
                let closest = add(a, scale(ab, t));
                let d = sub(self.pos[i], closest);
                let dist = dot(d, d).sqrt();
                mask[i] = (1.0 - dist / radius).clamp(0.0, 1.0);
            }
            return Ok(mask);
        }

        if let Some(spec) = key.strip_prefix("box:") {
            let nums: Vec<f32> = spec
                .split([':', ';', ' ', '/'])
                .flat_map(|p| p.split('x'))
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if nums.len() == 4 {
                let [x0, y0, bw, bh] = [nums[0], nums[1], nums[2], nums[3]];
                let w = self.size as f32;
                for y in 0..self.size {
                    let ny = (y as f32 + 0.5) / w;
                    for x in 0..self.size {
                        let nx = (x as f32 + 0.5) / w;
                        if nx >= x0 && nx <= x0 + bw && ny >= y0 && ny <= y0 + bh {
                            mask[(y * self.size + x) as usize] = 1.0;
                        }
                    }
                }
                return Ok(mask);
            } else if nums.len() == 6 {
                let [x0, y0, z0, x1, y1, z1] = [nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]];
                for i in 0..len {
                    if self.face[i] == EMPTY_FACE {
                        continue;
                    }
                    let p = self.pos[i];
                    if p[0] >= x0.min(x1)
                        && p[0] <= x0.max(x1)
                        && p[1] >= y0.min(y1)
                        && p[1] <= y0.max(y1)
                        && p[2] >= z0.min(z1)
                        && p[2] <= z0.max(z1)
                    {
                        mask[i] = 1.0;
                    }
                }
                return Ok(mask);
            }
            return Err(Error::new(
                Failure::Usage,
                "brush.bad_box",
                format!("invalid box '{spec}'"),
                "use box:x:y:w:h (normalized UV) or box:x0:y0:z0:x1:y1:z1 (metres)",
            ));
        }

        if let Some(spec) = key.strip_prefix("mask:") {
            let (mw, mh, rgba) = read_rgba_png(Path::new(spec.trim()))?;
            for y in 0..self.size {
                let sy = (((y as f32 + 0.5) / self.size as f32) * mh as f32).min(mh as f32 - 1.0) as u32;
                for x in 0..self.size {
                    let sx = (((x as f32 + 0.5) / self.size as f32) * mw as f32).min(mw as f32 - 1.0) as u32;
                    let si = ((sy * mw + sx) as usize) * 4;
                    let v = f32::from(rgba[si]) / 255.0;
                    mask[(y * self.size + x) as usize] = v;
                }
            }
            return Ok(mask);
        }

        match key.as_str() {
            "all" | "everywhere" | "whole" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        mask[i] = 1.0;
                    }
                }
            }
            "top" | "upper" | "upper-faces" | "sky" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        mask[i] = ((self.normal[i][2] - 0.28) / 0.52).clamp(0.0, 1.0);
                    }
                }
            }
            "bottom" | "under" | "underside" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        mask[i] = ((-self.normal[i][2] - 0.22) / 0.55).clamp(0.0, 1.0);
                    }
                }
            }
            "side" | "sides" | "walls" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        mask[i] = (1.0 - (self.normal[i][2].abs() - 0.18) / 0.48).clamp(0.0, 1.0);
                    }
                }
            }
            "edges" | "edge" | "wear" | "ridges" | "corners" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        let convex = ((self.curvature[i] - 0.10) / 0.45).clamp(0.0, 1.0);
                        let exposed = (1.0 - self.cavity[i] * 0.75).clamp(0.0, 1.0);
                        mask[i] = (convex * exposed).clamp(0.0, 1.0);
                    }
                }
            }
            "upper-edges" | "top-edges" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        let convex = ((self.curvature[i] - 0.08) / 0.42).clamp(0.0, 1.0);
                        let up = ((self.normal[i][2] + 0.05) / 0.65).clamp(0.0, 1.0);
                        let exposed = (1.0 - self.cavity[i] * 0.70).clamp(0.0, 1.0);
                        mask[i] = (convex * up * exposed).clamp(0.0, 1.0);
                    }
                }
            }
            "cracks" | "cavities" | "crevices" | "joints" | "recesses" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        let concave = ((-self.curvature[i] - 0.05) / 0.38).clamp(0.0, 1.0);
                        let cav = ((self.cavity[i] - 0.18) / 0.55).clamp(0.0, 1.0);
                        mask[i] = cav.max(concave * 0.92).clamp(0.0, 1.0);
                    }
                }
            }
            "under-ledges" | "overhangs" | "ledges" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        mask[i] = self.under_ledge[i];
                    }
                }
            }
            "rain" | "rain-runs" | "streaks" | "water-runs" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        mask[i] = self.rain[i];
                    }
                }
            }
            "lit" | "facing-light" | "sun" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        let ndl = dot(self.normal[i], light_dir);
                        mask[i] = ((ndl - 0.15) / 0.65).clamp(0.0, 1.0);
                    }
                }
            }
            "shadow" | "shaded" | "dark-side" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        let ndl = dot(self.normal[i], light_dir);
                        mask[i] = ((0.18 - ndl) / 0.65).clamp(0.0, 1.0);
                    }
                }
            }
            "outline" | "silhouette" | "rim" => {
                // Front view looks along +Y (toward camera is -Y).
                let view = [0.0f32, -1.0, 0.12];
                let view = normalize(view);
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        let grazing = 1.0 - dot(self.normal[i], view).abs();
                        mask[i] = ((grazing - 0.52) / 0.38).clamp(0.0, 1.0);
                    }
                }
            }
            "ground" | "low" | "base" | "bottom-third" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        mask[i] = ((0.36 - self.height_norm[i]) / 0.28).clamp(0.0, 1.0);
                    }
                }
            }
            "high" | "crown" | "top-third" => {
                for i in 0..len {
                    if self.face[i] != EMPTY_FACE {
                        mask[i] = ((self.height_norm[i] - 0.58) / 0.30).clamp(0.0, 1.0);
                    }
                }
            }
            _ => {
                return Err(Error::new(
                    Failure::Usage,
                    "brush.unknown_place",
                    format!("unknown place word '{raw}'"),
                    "run rendom paint list --kind places for valid place words",
                ));
            }
        }
        Ok(mask)
    }

    fn parse_between_points(&self, spec: &str) -> Result<([f32; 3], [f32; 3]), Error> {
        let (a_s, b_s) = spec.split_once(':').or_else(|| spec.split_once(';')).ok_or_else(|| {
            Error::new(
                Failure::Usage,
                "brush.bad_between",
                format!("between requires two endpoints separated by ':' or ';' in '{spec}'"),
                "use between:partA:partB or between:x0,y0,z0;x1,y1,z1",
            )
        })?;
        let resolve = |tok: &str| -> Result<[f32; 3], Error> {
            let t = tok.trim().to_ascii_lowercase();
            if let Some((_, c)) = self.part_centres.iter().find(|(n, _)| n.contains(&t)) {
                return Ok(*c);
            }
            let nums: Vec<f32> = t.split('/').filter_map(|s| s.parse().ok()).collect();
            if nums.len() == 3 {
                return Ok([nums[0], nums[1], nums[2]]);
            }
            Err(Error::new(
                Failure::NotFound,
                "brush.unknown_endpoint",
                format!("unknown between endpoint '{tok}'"),
                "name two mesh parts (e.g. between:seat:leg) or 3D coords x/y/z",
            ))
        };
        Ok((resolve(a_s)?, resolve(b_s)?))
    }

    /// Replays all strokes in `doc` cleanly onto a fresh atlas canvas backed by the model's base PBR maps,
    /// feeding the model's own curvature/cavity/normal tooth into the substrate so washes settle in hollows
    /// and dry brush catches convex edges!
    pub fn apply_document(&self, doc: &ModelPaintDoc) -> Result<(PaintCanvas, Mesh), Error> {
        let mut canvas = PaintCanvas::from_base(
            self.size,
            self.size,
            self.base_colour.clone(),
            Some(self.base_roughness.clone()),
            doc.paper,
            2026,
        );
        // Tie substrate tooth directly to the 3D model's own surface geometry (curvature & cavity)
        // blended with fine physical micro-grain so washes pool in real hollows and dry-brush wears ridges!
        let len = (self.size as usize) * (self.size as usize);
        for i in 0..len {
            if self.face[i] == EMPTY_FACE {
                continue;
            }
            let ridge = (0.5 + self.curvature[i] * 0.65 - self.cavity[i] * 0.55).clamp(0.0, 1.0);
            canvas.paper.elevation[i] = (canvas.paper.elevation[i] * 0.42 + ridge * 0.58).clamp(0.0, 1.0);
            canvas.paper.capacity[i] = (canvas.paper.capacity[i] * 0.38 + (0.20 + 0.80 * self.cavity[i]) * 0.62)
                .clamp(0.05, 0.99);
        }
        canvas.layers.clear();

        for rec in &doc.strokes {
            let mask = self.evaluate_place(&rec.where_expr, rec.light_dir)?;
            self.execute_model_stroke(&mut canvas, rec, &mask)?;
        }

        if canvas.layers.is_empty() {
            // Unpainted model stays bit-identical!
            return Ok((canvas, self.mesh.clone()));
        }

        let painted_mesh = self.bake_to_mesh(&canvas)?;
        Ok((canvas, painted_mesh))
    }

    fn execute_model_stroke(
        &self,
        canvas: &mut PaintCanvas,
        rec: &ModelStrokeRecord,
        mask: &[f32],
    ) -> Result<(), Error> {
        // Every stroke gets its own isolated masked layer so paint NEVER leaks outside `--where`!
        let layer_name = format!("{}_{}", rec.layer, rec.name);
        let li = canvas.ensure_layer(&layer_name);
        canvas.layers[li].blend = rec.blend;
        canvas.layers[li].mask = Some(mask.to_vec());

        let size_px = (rec.size_m * self.px_per_m).clamp(6.0, self.size as f32 * 0.35);
        let mut rng = Rng::new(rec.seed);

        // Collect candidate masked texels (stride 4 for speed while staying dense!).
        let stride = (self.size / 256).clamp(2, 8);
        let mut candidates: Vec<(u32, u32, f32)> = Vec::new();
        for y in (0..self.size).step_by(stride as usize) {
            for x in (0..self.size).step_by(stride as usize) {
                let m = mask[(y * self.size + x) as usize];
                if m > 0.12 {
                    candidates.push((x, y, m));
                }
            }
        }
        if candidates.is_empty() {
            return Ok(());
        }

        // Stamp mode (e.g. moss, mud, rust, scratch, crack, stain, leaf, drop).
        if let Some(pack_spec) = &rec.stamp {
            let pack = load_stamp_pack(pack_spec, rec.seed)?;
            let tint = match &rec.colour {
                Some(c) => Some(parse_colour(c)?),
                None => None,
            };
            // Scale scatter count proportionally to covered area so sparse cracks & wide walls both look right.
            let covered_area = candidates.len() as f32 * (stride * stride) as f32;
            let count = ((covered_area / (size_px * size_px * 0.72)) * (0.45 + 0.85 * rec.amount))
                .round()
                .clamp(6.0, 900.0) as usize;
            stamp_scatter(
                canvas,
                &layer_name,
                &pack,
                [0, 0, self.size, self.size],
                Some(mask),
                count,
                &StampPlacement {
                    tint,
                    size_px,
                    amount: rec.amount,
                    wild: rec.wild,
                    spacing: 0.46,
                    seed: rec.seed,
                    ..Default::default()
                },
            );
            return Ok(());
        }

        // Brush / Wash mode: generate form-following strokes across the masked surface!
        let brush = rec.brush.unwrap_or(BrushKind::Bristle);
        let fixed_colour = match &rec.colour {
            Some(c) => Some(parse_colour(c)?),
            None => None,
        };
        let is_rain = rec.where_expr.to_ascii_lowercase().contains("rain");

        let covered_area = candidates.len() as f32 * (stride * stride) as f32;
        let stroke_len = if rec.follow_base_colour {
            (size_px * 2.4).clamp(18.0, self.size as f32 * 0.14)
        } else if is_rain {
            (size_px * 3.8).clamp(24.0, self.size as f32 * 0.22)
        } else {
            (size_px * 2.1).clamp(16.0, self.size as f32 * 0.16)
        };
        let density_div = if rec.follow_base_colour { 0.42 } else { 0.85 };
        let stroke_count = ((covered_area / (size_px * stroke_len * density_div))
            * (0.40 + 0.90 * rec.amount))
            .round()
            .clamp(12.0, 950.0) as usize;

        if brush == BrushKind::Watercolour {
            // Batch several simulated wash paths into a cohesive translucent wash pass!
            let wash_n = stroke_count.clamp(6, 28);
            let mut charges = Vec::with_capacity(wash_n);
            let col = fixed_colour.unwrap_or_else(|| parse_colour("grime").unwrap());
            for s in 0..wash_n {
                let (cx, cy, _) = candidates[rng.index(candidates.len())];
                let dir = self.pick_stroke_dir(cx, cy, is_rain, rec.wild, &mut rng);
                let pts = build_natural_path(
                    &[
                        [cx as f32 - dir[0] * stroke_len * 0.5, cy as f32 - dir[1] * stroke_len * 0.5],
                        [cx as f32 + dir[0] * stroke_len * 0.5, cy as f32 + dir[1] * stroke_len * 0.5],
                    ],
                    0.92,
                );
                let _ = s;
                charges.push(WashCharge::from_stroke(
                    col,
                    rec.colour.as_deref(),
                    size_px,
                    rec.amount,
                    rec.wet,
                    pts,
                ));
            }
            simulate_wash(canvas, &layer_name, &charges, rec.seed, Some(34));
            return Ok(());
        }

        for s in 0..stroke_count {
            let (cx, cy, m_here) = candidates[rng.index(candidates.len())];
            let dir = self.pick_stroke_dir(cx, cy, is_rain, rec.wild, &mut rng);
            let len_s = stroke_len * rng.range(0.65, 1.35);
            let bend = rng.signed() * len_s * 0.14 * rec.wild;
            let perp = [-dir[1], dir[0]];
            let p0 = [cx as f32 - dir[0] * len_s * 0.5, cy as f32 - dir[1] * len_s * 0.5];
            let pm = [cx as f32 + perp[0] * bend, cy as f32 + perp[1] * bend];
            let p1 = [cx as f32 + dir[0] * len_s * 0.5, cy as f32 + dir[1] * len_s * 0.5];

            let col = if rec.follow_base_colour {
                // Hand-painted gouache: sample current visible surface colour (including earlier base coats!)
                // and add subtle warm-lit / cool-shadow artistic life!
                let idx = (cy * self.size + cx) as usize;
                let base = canvas.sample_display_pixel(cx, cy);
                let n = self.normal[idx];
                let warm_light = dot(n, normalize([0.5, -0.5, 0.7])) * 0.14;
                let lifted = [
                    (base[0] * (1.0 + warm_light * 0.9 + 0.03)).clamp(0.03, 0.96),
                    (base[1] * (1.0 + warm_light * 0.4 + 0.01)).clamp(0.03, 0.96),
                    (base[2] * (1.0 - warm_light * 0.6 + 0.01)).clamp(0.03, 0.96),
                ];
                jitter_colour(
                    lifted,
                    rng.signed() * (0.14 + 0.12 * rec.wild),
                    rng.signed() * (0.12 + 0.10 * rec.wild),
                    rng.signed() * 0.06,
                )
            } else {
                let c = fixed_colour.unwrap_or_else(|| parse_colour("raw-umber").unwrap());
                jitter_colour(
                    c,
                    rng.signed() * 0.12 * rec.wild,
                    rng.signed() * 0.08 * rec.wild,
                    rng.signed() * 0.05 * rec.wild,
                )
            };

            let sz = size_px * rng.range(0.72, 1.28);
            paint_stroke(
                canvas,
                &layer_name,
                &BrushStroke {
                    kind: brush,
                    colour: col,
                    size_px: sz,
                    amount: (rec.amount * (0.65 + 0.35 * m_here)).clamp(0.08, 1.0),
                    wild: rec.wild,
                    wet: rec.wet,
                    pressure: rng.range(0.78, 1.05),
                    seed: rec.seed ^ (s as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    points: build_natural_path(&[p0, pm, p1], 0.92),
                },
            );
        }

        Ok(())
    }

    fn pick_stroke_dir(&self, x: u32, y: u32, is_rain: bool, wild: f32, rng: &mut Rng) -> [f32; 2] {
        let i = (y * self.size + x) as usize;
        let base_dir = if is_rain {
            // Project gravity (-Z) into UV of this triangle!
            let fi = self.face[i];
            if fi != EMPTY_FACE {
                let c = self.mesh.triangles[fi as usize].map(|ci| self.mesh.corners[ci as usize]);
                let n = self.normal[i];
                let down = sub([0.0, 0.0, -1.0], scale(n, dot([0.0, 0.0, -1.0], n)));
                if dot(down, down) > 1e-4 {
                    project_3d_dir_to_uv(c, normalize(down))
                } else {
                    [0.0, 1.0]
                }
            } else {
                [0.0, 1.0]
            }
        } else {
            self.flow_uv[i]
        };
        let ang = base_dir[1].atan2(base_dir[0]) + rng.signed() * (if is_rain { 0.14 } else { 0.32 * wild + 0.08 });
        [ang.cos(), ang.sin()]
    }

    /// Bakes the composited `PaintCanvas` (`colour`, `roughness`, derived `normal` from `relief`)
    /// back into a clean static `Mesh` with UV island gutter dilation (zero seam bleeding!).
    pub fn bake_to_mesh(&self, canvas: &PaintCanvas) -> Result<Mesh, Error> {
        let comp = canvas.composite();
        let size = self.size;
        let len = (size as usize) * (size as usize);
        let padding = (size / 128).clamp(4, 16);

        // Dilate valid face texels out into UV gutters so mipmapping/bilinear filtering never pulls black seams!
        let owners = compute_gutter(&self.face, size, padding);

        // Derive tangent-space micro-normals from physical relief height and blend onto base normals!
        let uv_span_m = (size as f32 / self.px_per_m.max(1.0)).max(0.05);
        let px_m = (uv_span_m / size as f32).max(1e-5);
        let w = size as usize;

        let mut col_px = vec![0u8; len * 4];
        let mut rm_px = vec![0u8; len * 4];
        let mut norm_px = vec![0u8; len * 4];
        let mut has_relief = false;

        // Precompute per-valid-texel values.
        let mut valid_col = vec![[0u8; 4]; len];
        let mut valid_rm = vec![[0u8; 4]; len];
        let mut valid_norm = vec![[128u8, 128, 255, 255]; len];

        for y in 0..w {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(w - 1);
            for x in 0..w {
                let i = y * w + x;
                if self.face[i] == EMPTY_FACE {
                    continue;
                }
                let rgb = comp.display_rgb[i];
                valid_col[i] = [
                    linear_to_srgb(rgb[0]),
                    linear_to_srgb(rgb[1]),
                    linear_to_srgb(rgb[2]),
                    255,
                ];
                let r_u8 = (comp.roughness[i] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                let m_u8 = (self.base_metal[i] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                valid_rm[i] = [255, r_u8, m_u8, 255];

                // Blend relief gradient into base tangent-space normal!
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let h_l = if self.face[y * w + xm] != EMPTY_FACE { comp.relief[y * w + xm] } else { comp.relief[i] };
                let h_r = if self.face[y * w + xp] != EMPTY_FACE { comp.relief[y * w + xp] } else { comp.relief[i] };
                let h_u = if self.face[ym * w + x] != EMPTY_FACE { comp.relief[ym * w + x] } else { comp.relief[i] };
                let h_d = if self.face[yp * w + x] != EMPTY_FACE { comp.relief[yp * w + x] } else { comp.relief[i] };
                let dzdx = (h_r - h_l) / (2.0 * px_m);
                let dzdy = (h_d - h_u) / (2.0 * px_m);
                if dzdx.abs() > 1e-4 || dzdy.abs() > 1e-4 {
                    has_relief = true;
                }
                let bn = self.base_normal[i];
                let n = normalize([bn[0] - dzdx * 1.4, bn[1] - dzdy * 1.4, bn[2].max(0.25)]);
                valid_norm[i] = [
                    ((n[0] * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                    ((n[1] * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                    ((n[2] * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                    255,
                ];
            }
        }

        for i in 0..len {
            let src = owners[i];
            let o = i * 4;
            if src != EMPTY_FACE {
                let si = src as usize;
                col_px[o..o + 4].copy_from_slice(&valid_col[si]);
                rm_px[o..o + 4].copy_from_slice(&valid_rm[si]);
                norm_px[o..o + 4].copy_from_slice(&valid_norm[si]);
            } else {
                col_px[o..o + 4].copy_from_slice(&[128, 128, 128, 255]);
                rm_px[o..o + 4].copy_from_slice(&[255, 192, 0, 255]);
                norm_px[o..o + 4].copy_from_slice(&[128, 128, 255, 255]);
            }
        }

        let mut out = self.mesh.clone();
        out.pictures.clear();
        let col_idx = out.pictures.len() as u32;
        out.pictures.push(Picture {
            name: "paint_colour".into(),
            size: [size, size],
            pixels: col_px,
        });
        let rm_idx = out.pictures.len() as u32;
        out.pictures.push(Picture {
            name: "paint_roughness".into(),
            size: [size, size],
            pixels: rm_px,
        });
        let norm_paint = if has_relief || self.mesh.materials.iter().any(|m| m.normal_picture.is_some()) {
            let n_idx = out.pictures.len() as u32;
            out.pictures.push(Picture {
                name: "paint_normal".into(),
                size: [size, size],
                pixels: norm_px,
            });
            Some((Paint { picture: n_idx, beyond: [Beyond::Hold; 2] }, 1.0))
        } else {
            None
        };

        for corner in &mut out.corners {
            corner.colour = [1.0; 4];
        }
        for mat in &mut out.materials {
            mat.colour = [1.0; 4];
            mat.rough = 1.0;
            mat.metal = 1.0;
            mat.colour_picture = Some(Paint {
                picture: col_idx,
                beyond: [Beyond::Hold; 2],
            });
            mat.rough_picture = Some(Paint {
                picture: rm_idx,
                beyond: [Beyond::Hold; 2],
            });
            mat.normal_picture = norm_paint;
        }
        Ok(out)
    }
}

/// Expands a named weathering / painterly recipe into concrete recorded `ModelStrokeRecord`s
/// so every component of the recipe can be inspected, adjusted, or undone individually!
pub fn expand_recipe(
    recipe: &str,
    where_override: Option<&str>,
    amount: f32,
    diameter_m: f32,
    seed: u64,
    by: Option<&str>,
) -> Result<Vec<ModelStrokeRecord>, Error> {
    let key = recipe.trim().to_ascii_lowercase().replace('_', "-");
    let amt = amount.clamp(0.05, 1.0);
    let author = by.map(str::to_owned);
    let scope = |default_where: &str| -> String {
        match where_override {
            Some(w) if !w.trim().is_empty() && w.trim() != "all" => format!("{default_where}+{w}"),
            _ => default_where.to_owned(),
        }
    };
    let d = diameter_m.max(0.1);

    let recs = match key.as_str() {
        "old" => vec![
            ModelStrokeRecord {
                name: format!("old_edges_{seed}"),
                layer: "wear".into(),
                by: author.clone(),
                where_expr: scope("upper-edges"),
                brush: Some(BrushKind::Dry),
                stamp: None,
                colour: Some("worn-wood".into()),
                size_m: d * 0.075,
                amount: (amt * 0.82).clamp(0.1, 1.0),
                wild: 0.55,
                wet: 0.15,
                blend: BlendMode::Over,
                seed: seed ^ 11,
                light_dir: None,
                follow_base_colour: false,
            },
            ModelStrokeRecord {
                name: format!("old_grime_{seed}"),
                layer: "grime".into(),
                by: author.clone(),
                where_expr: scope("cracks"),
                brush: Some(BrushKind::Watercolour),
                stamp: None,
                colour: Some("grime".into()),
                size_m: d * 0.09,
                amount: (amt * 0.78).clamp(0.1, 1.0),
                wild: 0.45,
                wet: 0.75,
                blend: BlendMode::Multiply,
                seed: seed ^ 23,
                light_dir: None,
                follow_base_colour: false,
            },
            ModelStrokeRecord {
                name: format!("old_scratches_{seed}"),
                layer: "scratches".into(),
                by: author.clone(),
                where_expr: scope("upper-edges,top"),
                brush: None,
                stamp: Some("scratch".into()),
                colour: Some("worn-wood".into()),
                size_m: d * 0.11,
                amount: (amt * 0.65).clamp(0.1, 1.0),
                wild: 0.72,
                wet: 0.1,
                blend: BlendMode::Over,
                seed: seed ^ 37,
                light_dir: None,
                follow_base_colour: false,
            },
            ModelStrokeRecord {
                name: format!("old_stain_{seed}"),
                layer: "stain".into(),
                by: author,
                where_expr: scope("top"),
                brush: None,
                stamp: Some("stain".into()),
                colour: Some("stain".into()),
                size_m: d * 0.24,
                amount: (amt * 0.55).clamp(0.1, 1.0),
                wild: 0.45,
                wet: 0.6,
                blend: BlendMode::Multiply,
                seed: seed ^ 43,
                light_dir: None,
                follow_base_colour: false,
            },
        ],
        "dusty" => vec![
            ModelStrokeRecord {
                name: format!("dust_top_{seed}"),
                layer: "dust".into(),
                by: author.clone(),
                where_expr: scope("upper"),
                brush: Some(BrushKind::Chalk),
                stamp: None,
                colour: Some("dust".into()),
                size_m: d * 0.14,
                amount: (amt * 0.75).clamp(0.1, 1.0),
                wild: 0.50,
                wet: 0.05,
                blend: BlendMode::Over,
                seed: seed ^ 17,
                light_dir: None,
                follow_base_colour: false,
            },
            ModelStrokeRecord {
                name: format!("dust_cracks_{seed}"),
                layer: "dust".into(),
                by: author,
                where_expr: scope("cracks"),
                brush: Some(BrushKind::Airbrush),
                stamp: None,
                colour: Some("sand".into()),
                size_m: d * 0.12,
                amount: (amt * 0.60).clamp(0.1, 1.0),
                wild: 0.40,
                wet: 0.05,
                blend: BlendMode::Over,
                seed: seed ^ 29,
                light_dir: None,
                follow_base_colour: false,
            },
        ],
        "wet" => vec![
            ModelStrokeRecord {
                name: format!("wet_top_{seed}"),
                layer: "wetness".into(),
                by: author.clone(),
                where_expr: scope("upper"),
                brush: Some(BrushKind::Airbrush),
                stamp: None,
                colour: Some("rain".into()),
                size_m: d * 0.16,
                amount: (amt * 0.42).clamp(0.1, 1.0),
                wild: 0.35,
                wet: 0.98,
                blend: BlendMode::Multiply,
                seed: seed ^ 51,
                light_dir: None,
                follow_base_colour: false,
            },
            ModelStrokeRecord {
                name: format!("wet_rain_{seed}"),
                layer: "wetness".into(),
                by: author,
                where_expr: scope("rain-runs"),
                brush: Some(BrushKind::Bristle),
                stamp: None,
                colour: Some("rain".into()),
                size_m: d * 0.055,
                amount: (amt * 0.62).clamp(0.1, 1.0),
                wild: 0.30,
                wet: 0.98,
                blend: BlendMode::Multiply,
                seed: seed ^ 59,
                light_dir: None,
                follow_base_colour: false,
            },
        ],
        "mossy" => vec![
            ModelStrokeRecord {
                name: format!("moss_damp_{seed}"),
                layer: "moss_base".into(),
                by: author.clone(),
                where_expr: scope("cracks,upper+low"),
                brush: Some(BrushKind::Watercolour),
                stamp: None,
                colour: Some("olive".into()),
                size_m: d * 0.12,
                amount: (amt * 0.72).clamp(0.1, 1.0),
                wild: 0.50,
                wet: 0.85,
                blend: BlendMode::Multiply,
                seed: seed ^ 61,
                light_dir: None,
                follow_base_colour: false,
            },
            ModelStrokeRecord {
                name: format!("moss_tufts_{seed}"),
                layer: "moss".into(),
                by: author,
                where_expr: scope("upper,cracks"),
                brush: None,
                stamp: Some("moss".into()),
                colour: None,
                size_m: d * 0.12,
                amount: (amt * 0.92).clamp(0.1, 1.0),
                wild: 0.78,
                wet: 0.40,
                blend: BlendMode::Over,
                seed: seed ^ 67,
                light_dir: None,
                follow_base_colour: false,
            },
        ],
        "rusty" => vec![
            ModelStrokeRecord {
                name: format!("rust_blooms_{seed}"),
                layer: "rust".into(),
                by: author.clone(),
                where_expr: scope("cracks,under-ledges"),
                brush: None,
                stamp: Some("rust".into()),
                colour: None,
                size_m: d * 0.13,
                amount: (amt * 0.90).clamp(0.1, 1.0),
                wild: 0.75,
                wet: 0.25,
                blend: BlendMode::Over,
                seed: seed ^ 71,
                light_dir: None,
                follow_base_colour: false,
            },
            ModelStrokeRecord {
                name: format!("rust_streaks_{seed}"),
                layer: "rust_runs".into(),
                by: author,
                where_expr: scope("rain-runs"),
                brush: Some(BrushKind::Dry),
                stamp: None,
                colour: Some("rust".into()),
                size_m: d * 0.055,
                amount: (amt * 0.65).clamp(0.1, 1.0),
                wild: 0.45,
                wet: 0.50,
                blend: BlendMode::Multiply,
                seed: seed ^ 79,
                light_dir: None,
                follow_base_colour: false,
            },
        ],
        "sunbleached" => vec![
            ModelStrokeRecord {
                name: format!("bleach_top_{seed}"),
                layer: "bleach".into(),
                by: author.clone(),
                where_expr: scope("upper,lit"),
                brush: Some(BrushKind::Chalk),
                stamp: None,
                colour: Some("sunbleached".into()),
                size_m: d * 0.15,
                amount: (amt * 0.68).clamp(0.1, 1.0),
                wild: 0.42,
                wet: 0.05,
                blend: BlendMode::Over,
                seed: seed ^ 83,
                light_dir: None,
                follow_base_colour: false,
            },
            ModelStrokeRecord {
                name: format!("bleach_edges_{seed}"),
                layer: "bleach".into(),
                by: author,
                where_expr: scope("upper-edges"),
                brush: Some(BrushKind::Dry),
                stamp: None,
                colour: Some("chalk".into()),
                size_m: d * 0.08,
                amount: (amt * 0.58).clamp(0.1, 1.0),
                wild: 0.50,
                wet: 0.05,
                blend: BlendMode::Over,
                seed: seed ^ 89,
                light_dir: None,
                follow_base_colour: false,
            },
        ],
        "hand-painted" => vec![
            ModelStrokeRecord {
                name: format!("gouache_base_{seed}"),
                layer: "gouache".into(),
                by: author.clone(),
                where_expr: scope("all"),
                brush: Some(BrushKind::Gouache),
                stamp: None,
                colour: None,
                size_m: d * 0.095,
                amount: (amt * 0.95).clamp(0.2, 1.0),
                wild: 0.52,
                wet: 0.45,
                blend: BlendMode::Over,
                seed: seed ^ 97,
                light_dir: None,
                follow_base_colour: true,
            },
            ModelStrokeRecord {
                name: format!("gouache_detail_{seed}"),
                layer: "gouache_accent".into(),
                by: author.clone(),
                where_expr: scope("all"),
                brush: Some(BrushKind::Gouache),
                stamp: None,
                colour: None,
                size_m: d * 0.052,
                amount: (amt * 0.85).clamp(0.2, 1.0),
                wild: 0.62,
                wet: 0.40,
                blend: BlendMode::Over,
                seed: seed ^ 103,
                light_dir: None,
                follow_base_colour: true,
            },
            ModelStrokeRecord {
                name: format!("gouache_highlights_{seed}"),
                layer: "gouache_edge".into(),
                by: author,
                where_expr: scope("upper-edges"),
                brush: Some(BrushKind::Dry),
                stamp: None,
                colour: Some("cream".into()),
                size_m: d * 0.045,
                amount: (amt * 0.36).clamp(0.1, 0.8),
                wild: 0.48,
                wet: 0.25,
                blend: BlendMode::Over,
                seed: seed ^ 109,
                light_dir: None,
                follow_base_colour: false,
            },
        ],
        _ => {
            return Err(Error::new(
                Failure::Usage,
                "brush.unknown_recipe",
                format!("unknown recipe '{recipe}'"),
                "use one of: old, dusty, wet, mossy, rusty, sunbleached, hand-painted",
            ));
        }
    };
    Ok(recs)
}

/// Fast CPU orthographic shaded turntable render of a static `Mesh` (used for instant before/after previews!).
pub fn render_model_preview_rgba(mesh: &Mesh, size: u32, yaw_deg: f32, pitch_deg: f32) -> Vec<u8> {
    let s = size.clamp(128, 1024);
    let len = (s as usize) * (s as usize);
    let mut zbuf = vec![f32::NEG_INFINITY; len];
    let mut out = vec![0u8; len * 4];
    // Soft neutral studio backdrop gradient.
    for y in 0..s {
        let g = (232.0 - 24.0 * (y as f32 / s as f32)) as u8;
        for x in 0..s {
            let o = ((y * s + x) as usize) * 4;
            out[o] = g;
            out[o + 1] = g.saturating_sub(3);
            out[o + 2] = g.saturating_sub(8);
            out[o + 3] = 255;
        }
    }

    let [bmin, bmax] = mesh.bounds;
    let center = scale(add(bmin, bmax), 0.5);
    let span = sub(bmax, bmin);
    let radius = (dot(span, span).sqrt() * 0.52).max(1e-4);

    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    // Camera axes: right, up, toward_camera (starting from front = -Y, Z up).
    let right = [cy, sy, 0.0];
    let toward = [sy * cp, -cy * cp, sp];
    let up = cross(toward, right);

    let key_l = normalize([0.48, -0.58, 0.66]);
    let fill_l = normalize([-0.65, -0.25, 0.35]);

    let mut tri_mat = vec![0usize; mesh.triangles.len()];
    for part in &mesh.parts {
        let start = part.first as usize;
        let end = (start + part.count as usize).min(mesh.triangles.len());
        tri_mat[start..end].fill(part.material as usize);
    }

    let half = s as f32 * 0.5;
    let scale_px = (s as f32 * 0.44) / radius;

    for (ti, tri) in mesh.triangles.iter().enumerate() {
        let c = tri.map(|i| mesh.corners[i as usize]);
        let proj = c.map(|v| {
            let d = sub(v.place, center);
            [
                half + dot(d, right) * scale_px,
                half - dot(d, up) * scale_px,
                dot(d, toward),
            ]
        });
        // Backface cull in screen space.
        let area = (proj[1][0] - proj[0][0]) * (proj[2][1] - proj[0][1])
            - (proj[1][1] - proj[0][1]) * (proj[2][0] - proj[0][0]);
        if area.abs() < 1e-4 {
            continue;
        }
        let min_x = proj[0][0].min(proj[1][0]).min(proj[2][0]).floor().max(0.0) as u32;
        let max_x = proj[0][0].max(proj[1][0]).max(proj[2][0]).ceil().min(s as f32 - 1.0) as u32;
        let min_y = proj[0][1].min(proj[1][1]).min(proj[2][1]).floor().max(0.0) as u32;
        let max_y = proj[0][1].max(proj[1][1]).max(proj[2][1]).ceil().min(s as f32 - 1.0) as u32;

        let mat = &mesh.materials[tri_mat[ti]];
        let inv_a = 1.0 / area;

        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = ((proj[1][0] - px) * (proj[2][1] - py) - (proj[1][1] - py) * (proj[2][0] - px)) * inv_a;
                let w1 = ((proj[2][0] - px) * (proj[0][1] - py) - (proj[2][1] - py) * (proj[0][0] - px)) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let depth = w0 * proj[0][2] + w1 * proj[1][2] + w2 * proj[2][2];
                let idx = (y * s + x) as usize;
                if depth <= zbuf[idx] {
                    continue;
                }
                zbuf[idx] = depth;
                let bw = [w0, w1, w2];
                let uv = [dot(c.map(|v| v.uv[0]), bw), dot(c.map(|v| v.uv[1]), bw)];
                let raw_n: Vec3 = std::array::from_fn(|k| dot(c.map(|v| v.normal[k]), bw));
                let mut n = if dot(raw_n, raw_n) > 1e-12 {
                    normalize(raw_n)
                } else {
                    normalize(cross(sub(c[1].place, c[0].place), sub(c[2].place, c[0].place)))
                };
                // Apply tangent-space normal map perturbation so impasto relief & scratches catch light!
                if let Some((np, nscale)) = mat.normal_picture {
                    let ns = sample_mesh_pic(&mesh.pictures[np.picture as usize], np, uv, true);
                    let tn = [(ns[0] * 2.0 - 1.0) * nscale, (ns[1] * 2.0 - 1.0) * nscale, (ns[2] * 2.0 - 1.0).max(0.1)];
                    let (t_vec, b_vec) = triangle_tangent(c, n);
                    n = normalize(add(
                        add(scale(t_vec, tn[0]), scale(b_vec, tn[1])),
                        scale(n, tn[2]),
                    ));
                }
                let base_tex = mat.colour_picture.map_or([1.0; 3], |tp| {
                    sample_mesh_pic(&mesh.pictures[tp.picture as usize], tp, uv, false)
                });
                let vcol: [f32; 3] = std::array::from_fn(|k| dot(c.map(|v| v.colour[k]), bw));
                let albedo = [
                    (base_tex[0] * mat.colour[0] * vcol[0]).clamp(0.0, 1.0),
                    (base_tex[1] * mat.colour[1] * vcol[1]).clamp(0.0, 1.0),
                    (base_tex[2] * mat.colour[2] * vcol[2]).clamp(0.0, 1.0),
                ];
                let rough = mat.rough_picture.map_or(mat.rough, |tp| {
                    let s = sample_mesh_pic(&mesh.pictures[tp.picture as usize], tp, uv, true);
                    (mat.rough * s[1]).clamp(0.05, 1.0)
                });
                // Simple physically grounded studio lighting (key + sky fill + specular sheen).
                let ndl_k = dot(n, key_l).max(0.0);
                let ndl_f = dot(n, fill_l).max(0.0);
                let sky = (0.5 + 0.5 * n[2]).clamp(0.0, 1.0);
                let h_vec = normalize(add(key_l, toward));
                let ndh = dot(n, h_vec).max(0.0);
                let shin = (2.0 / (rough * rough) - 2.0).clamp(2.0, 128.0);
                let spec = ndh.powf(shin) * (1.0 - rough).powi(2) * 0.35;
                let irr = 0.24 * sky + 0.72 * ndl_k + 0.20 * ndl_f;
                let o = idx * 4;
                out[o] = linear_to_srgb((albedo[0] * irr + spec).clamp(0.0, 1.0));
                out[o + 1] = linear_to_srgb((albedo[1] * irr + spec).clamp(0.0, 1.0));
                out[o + 2] = linear_to_srgb((albedo[2] * irr + spec).clamp(0.0, 1.0));
                out[o + 3] = 255;
            }
        }
    }
    out
}

/// Renders a compact side-by-side 3D before/after comparison PNG for an agent to inspect immediately!
pub fn write_model_before_after_png(
    path: &Path,
    before_mesh: &Mesh,
    after_mesh: &Mesh,
    panel_size: u32,
) -> Result<[u32; 2], Error> {
    let b = render_model_preview_rgba(before_mesh, panel_size, 32.0, 22.0);
    let a = render_model_preview_rgba(after_mesh, panel_size, 32.0, 22.0);
    write_before_after_png(path, panel_size, panel_size, &b, &a, panel_size)
}

/// Renders a 4-angle turnaround contact sheet (0°, 90°, 180°, 270°; top row BEFORE, bottom row AFTER).
pub fn write_model_turntable_png(
    path: &Path,
    before_mesh: &Mesh,
    after_mesh: &Mesh,
    panel_size: u32,
) -> Result<[u32; 2], Error> {
    let s = panel_size.clamp(256, 768);
    let gap = 4u32;
    let out_w = s * 4 + gap * 3;
    let out_h = s * 2 + gap;
    let mut out = vec![36u8; (out_w as usize) * (out_h as usize) * 4];
    for p in out.chunks_exact_mut(4) {
        p[3] = 255;
    }
    let angles = [25.0f32, 115.0, 205.0, 295.0];
    for (col, &yaw) in angles.iter().enumerate() {
        let top = render_model_preview_rgba(before_mesh, s, yaw, 20.0);
        let bot = render_model_preview_rgba(after_mesh, s, yaw, 20.0);
        let x_off = col as u32 * (s + gap);
        for y in 0..s {
            let si = ((y * s) as usize) * 4;
            let row_bytes = (s as usize) * 4;
            let di_top = ((y * out_w + x_off) as usize) * 4;
            let di_bot = (((y + s + gap) * out_w + x_off) as usize) * 4;
            out[di_top..di_top + row_bytes].copy_from_slice(&top[si..si + row_bytes]);
            out[di_bot..di_bot + row_bytes].copy_from_slice(&bot[si..si + row_bytes]);
        }
    }
    crate::tile::write_rgba_png(path, out_w, out_h, &out)?;
    Ok([out_w, out_h])
}

// ---------------------------------------------------------------------------
// Internal geometry helpers
// ---------------------------------------------------------------------------

fn compute_vertex_curvature(mesh: &Mesh, diameter_m: f32) -> Vec<f32> {
    let n = mesh.corners.len();
    let mut sum_pos = vec![[0.0f32; 3]; n];
    let mut cnt = vec![0u32; n];
    // Also weld coincident positions via quantized grid key so split UV-seam vertices still see neighbours!
    let scale_q = (1000.0 / diameter_m.max(0.01)).clamp(50.0, 50_000.0);
    let mut pos_map: std::collections::HashMap<(i64, i64, i64), ([f32; 3], [f32; 3], u32)> =
        std::collections::HashMap::with_capacity(n);

    for tri in &mesh.triangles {
        for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let pa = mesh.corners[a as usize].place;
            let pb = mesh.corners[b as usize].place;
            sum_pos[a as usize] = add(sum_pos[a as usize], pb);
            cnt[a as usize] += 1;
            sum_pos[b as usize] = add(sum_pos[b as usize], pa);
            cnt[b as usize] += 1;
        }
    }
    for (i, c) in mesh.corners.iter().enumerate() {
        let key = (
            (c.place[0] * scale_q).round() as i64,
            (c.place[1] * scale_q).round() as i64,
            (c.place[2] * scale_q).round() as i64,
        );
        let entry = pos_map.entry(key).or_insert(([0.0; 3], [0.0; 3], 0));
        if cnt[i] > 0 {
            entry.0 = add(entry.0, sum_pos[i]);
            entry.1 = add(entry.1, scale(c.normal, cnt[i] as f32));
            entry.2 += cnt[i];
        }
    }

    let norm_scale = (diameter_m * 0.04).max(0.002);
    mesh.corners
        .iter()
        .map(|c| {
            let key = (
                (c.place[0] * scale_q).round() as i64,
                (c.place[1] * scale_q).round() as i64,
                (c.place[2] * scale_q).round() as i64,
            );
            let Some(&(sp, sn, total)) = pos_map.get(&key) else {
                return 0.0;
            };
            if total == 0 {
                return 0.0;
            }
            let avg_nb = scale(sp, 1.0 / total as f32);
            let avg_n = if dot(sn, sn) > 1e-10 { normalize(sn) } else { c.normal };
            // Positive when vertex juts outward relative to neighbours (convex edge!), negative in cracks!
            let lap = sub(c.place, avg_nb);
            (dot(lap, avg_n) / norm_scale).clamp(-1.0, 1.0)
        })
        .collect()
}

fn probe_cavity_and_ledge(
    tree: &TriMesh,
    p: Vec3,
    n: Vec3,
    ao_radius: f32,
    ledge_radius: f32,
) -> (f32, f32) {
    let nv = Vector::from_array(n);
    let along = (if nv.z.abs() < 0.85 { Vector::Z } else { Vector::X })
        .cross(nv)
        .normalize();
    let across = nv.cross(along);
    let origin = Vector::from_array(p) + nv * (ao_radius * 0.004).max(1e-4);

    // 6 golden-angle hemisphere rays for cavity / ambient occlusion.
    let mut blocked = 0u32;
    const RAYS: u32 = 6;
    for i in 0..RAYS {
        let h = (i as f32 + 0.5) / RAYS as f32;
        let ang = i as f32 * 2.399_963_1;
        let (s, c) = ang.sin_cos();
        let dir = (along * c + across * s) * h.sqrt() + nv * (1.0 - h).sqrt();
        let ray = Ray::new(origin, dir);
        if tree.cast_local_ray(&ray, ao_radius, false).is_some() {
            blocked += 1;
        }
    }
    let cavity = blocked as f32 / RAYS as f32;

    // Under-ledge check: cast upward & slightly outward rays to detect overhanging geometry directly above!
    let up_hit = if n[2] < 0.55 {
        let up_dir = (Vector::Z + nv * 0.35).normalize();
        let ray = Ray::new(origin, up_dir);
        if let Some(t) = tree.cast_local_ray(&ray, ledge_radius, false) {
            (1.0 - t / ledge_radius).clamp(0.0, 1.0) * (1.0 - n[2].max(0.0))
        } else {
            0.0
        }
    } else {
        0.0
    };
    (cavity, up_hit)
}

fn compute_rain_runs(
    size: u32,
    face: &[u32],
    pos: &[[f32; 3]],
    normal: &[[f32; 3]],
    curvature: &[f32],
    height_norm: &[f32],
    diameter_m: f32,
    seed: u64,
) -> Vec<f32> {
    let len = (size as usize) * (size as usize);
    let mut rain = vec![0.0f32; len];
    let streak_freq = (14.0 / diameter_m.max(0.1)).clamp(2.5, 45.0);

    for i in 0..len {
        if face[i] == EMPTY_FACE {
            continue;
        }
        let n = normal[i];
        // Rain runs down steep and vertical side walls (`-0.25 < n.z < 0.72`).
        let slope = (1.0 - ((n[2] - 0.15).abs() / 0.65)).clamp(0.0, 1.0);
        if slope <= 0.05 {
            continue;
        }
        let p = pos[i];
        // Horizontally coherent vertical drip bands in 3D space (using X,Y phase + slow Z drift).
        let drip_a = crate::rng::fbm_2d(p[0] * streak_freq, p[1] * streak_freq, 3, seed ^ 0xA1B2);
        let drip_b = crate::rng::fbm_2d(
            p[0] * streak_freq * 2.3 + p[2] * streak_freq * 0.12,
            p[1] * streak_freq * 2.3 - p[2] * streak_freq * 0.12,
            2,
            seed ^ 0xC3D4,
        );
        // Streaks are strongest in upper/mid zones below ledges and ridges, tapering naturally downward.
        let band = ((drip_a * 0.65 + drip_b * 0.35 - 0.44) / 0.28).clamp(0.0, 1.0);
        let top_feed = (0.35 + 0.65 * height_norm[i] + 0.25 * curvature[i].max(0.0)).clamp(0.0, 1.0);
        rain[i] = (slope * band * top_feed).clamp(0.0, 1.0);
    }
    rain
}

fn project_3d_dir_to_uv([a, b, c]: [Corner; 3], dir_3d: Vec3) -> [f32; 2] {
    let e1 = sub(b.place, a.place);
    let e2 = sub(c.place, a.place);
    let d11 = dot(e1, e1);
    let d12 = dot(e1, e2);
    let d22 = dot(e2, e2);
    let det = d11 * d22 - d12 * d12;
    if det.abs() < 1e-12 {
        return [1.0, 0.0];
    }
    let r1 = dot(dir_3d, e1);
    let r2 = dot(dir_3d, e2);
    let w1 = (d22 * r1 - d12 * r2) / det;
    let w2 = (d11 * r2 - d12 * r1) / det;
    let du = w1 * (b.uv[0] - a.uv[0]) + w2 * (c.uv[0] - a.uv[0]);
    let dv = w1 * (b.uv[1] - a.uv[1]) + w2 * (c.uv[1] - a.uv[1]);
    let l = (du * du + dv * dv).sqrt();
    if l > 1e-6 { [du / l, dv / l] } else { [1.0, 0.0] }
}

fn triangle_tangent([a, b, c]: [Corner; 3], normal: Vec3) -> (Vec3, Vec3) {
    let buv = [b.uv[0] - a.uv[0], b.uv[1] - a.uv[1]];
    let cuv = [c.uv[0] - a.uv[0], c.uv[1] - a.uv[1]];
    let sign = (buv[0] * cuv[1] - buv[1] * cuv[0]).signum();
    if sign == 0.0 {
        let t = if normal[2].abs() < 0.85 {
            normalize(cross([0.0, 0.0, 1.0], normal))
        } else {
            normalize(cross([1.0, 0.0, 0.0], normal))
        };
        return (t, cross(normal, t));
    }
    let bp = sub(b.place, a.place);
    let cp = sub(c.place, a.place);
    let u = scale(sub(scale(bp, cuv[1]), scale(cp, buv[1])), sign);
    let v = scale(sub(scale(cp, buv[0]), scale(bp, cuv[0])), sign);
    let t_raw = sub(u, scale(normal, dot(normal, u)));
    let t = if dot(t_raw, t_raw) > 1e-12 { normalize(t_raw) } else { [1.0, 0.0, 0.0] };
    let cw = cross(normal, t);
    let s = if dot(cw, v) < 0.0 { -1.0 } else { 1.0 };
    (t, scale(cw, s))
}

fn raster_uv_tri(size: u32, tri: [[f32; 2]; 3], mut visit: impl FnMut(usize, [f32; 3])) {
    let area = (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1])
        - (tri[1][1] - tri[0][1]) * (tri[2][0] - tri[0][0]);
    if area.abs() < 1e-6 {
        return;
    }
    let inv = 1.0 / area;
    let x0 = tri[0][0].min(tri[1][0]).min(tri[2][0]).floor().max(0.0) as u32;
    let x1 = tri[0][0].max(tri[1][0]).max(tri[2][0]).ceil().min(size as f32 - 1.0) as u32;
    let y0 = tri[0][1].min(tri[1][1]).min(tri[2][1]).floor().max(0.0) as u32;
    let y1 = tri[0][1].max(tri[1][1]).max(tri[2][1]).ceil().min(size as f32 - 1.0) as u32;
    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            let w0 = ((tri[1][0] - px) * (tri[2][1] - py) - (tri[1][1] - py) * (tri[2][0] - px)) * inv;
            let w1 = ((tri[2][0] - px) * (tri[0][1] - py) - (tri[2][1] - py) * (tri[0][0] - px)) * inv;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                visit((y * size + x) as usize, [w0.max(0.0), w1.max(0.0), w2.max(0.0)]);
            }
        }
    }
}

fn sample_mesh_pic(pic: &Picture, paint: Paint, uv: [f32; 2], linear: bool) -> [f32; 3] {
    let [w, h] = pic.size;
    let x = uv[0] * w as f32 - 0.5;
    let y = uv[1] * h as f32 - 0.5;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let wrap = |v: i32, lim: u32, mode: Beyond| -> usize {
        let s = lim as i32;
        (match mode {
            Beyond::Repeat => v.rem_euclid(s),
            Beyond::Hold => v.clamp(0, s - 1),
            Beyond::Mirror => {
                let q = v.rem_euclid(s * 2);
                q.min(2 * s - q - 1)
            }
        }) as usize
    };
    let get = |dx: i32, dy: i32| -> [f32; 3] {
        let sx = wrap(x.floor() as i32 + dx, w, paint.beyond[0]);
        let sy = wrap(y.floor() as i32 + dy, h, paint.beyond[1]);
        let o = 4 * (sy * w as usize + sx);
        std::array::from_fn(|k| {
            let v = pic.pixels[o + k];
            if linear { f32::from(v) / 255.0 } else { srgb_to_linear(v) }
        })
    };
    let top = add(scale(get(0, 0), 1.0 - fx), scale(get(1, 0), fx));
    let bot = add(scale(get(0, 1), 1.0 - fx), scale(get(1, 1), fx));
    add(scale(top, 1.0 - fy), scale(bot, fy))
}

fn compute_gutter(face: &[u32], size: u32, padding: u32) -> Vec<u32> {
    let len = (size as usize) * (size as usize);
    let mut owners: Vec<u32> = (0..len)
        .map(|i| if face[i] != EMPTY_FACE { i as u32 } else { EMPTY_FACE })
        .collect();
    let mut queue = VecDeque::new();
    let w = size as i32;
    let dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    for y in 0..w {
        for x in 0..w {
            let i = (y * w + x) as usize;
            if owners[i] != EMPTY_FACE {
                let edge = dirs.iter().any(|&(dx, dy)| {
                    let nx = x + dx;
                    let ny = y + dy;
                    nx >= 0 && nx < w && ny >= 0 && ny < w && owners[(ny * w + nx) as usize] == EMPTY_FACE
                });
                if edge {
                    queue.push_back(i as u32);
                }
            }
        }
    }
    for _ in 0..padding {
        let wave = queue.len();
        if wave == 0 {
            break;
        }
        for _ in 0..wave {
            let cur = queue.pop_front().unwrap();
            let cx = (cur % size) as i32;
            let cy = (cur / size) as i32;
            for &(dx, dy) in &dirs {
                let nx = cx + dx;
                let ny = cy + dy;
                if nx >= 0 && nx < w && ny >= 0 && ny < w {
                    let ni = (ny * w + nx) as usize;
                    if owners[ni] == EMPTY_FACE {
                        owners[ni] = owners[cur as usize];
                        queue.push_back(ni as u32);
                    }
                }
            }
        }
    }
    owners
}

fn parse_height_range(spec: &str, bounds: [Vec3; 2]) -> Result<(f32, f32), Error> {
    let z_span = (bounds[1][2] - bounds[0][2]).max(1e-4);
    let (a, b) = spec.split_once("..").ok_or_else(|| {
        Error::new(
            Failure::Usage,
            "brush.bad_height",
            format!("height range '{spec}' needs '..'"),
            "use height:0..0.3m or height:0..0.5",
        )
    })?;
    let parse_val = |s: &str| -> Result<f32, Error> {
        let t = s.trim();
        if let Some(m) = t.strip_suffix('m') {
            m.parse::<f32>().map_err(|_| {
                Error::new(Failure::Usage, "brush.bad_height", format!("bad height '{t}'"), "use metres like 0.3m")
            })
        } else {
            let f = t.parse::<f32>().map_err(|_| {
                Error::new(Failure::Usage, "brush.bad_height", format!("bad height '{t}'"), "use 0..1 or metres like 0.3m")
            })?;
            Ok(f * z_span)
        }
    };
    Ok((parse_val(a)?, parse_val(b)?))
}
