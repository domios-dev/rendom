//! Even point sampling inside letters or along outlines, saved as `rendom.table/1` files,
//! plus deterministic fall-apart-and-return motion.

use crate::distance::{DistanceLayer, SavedFile, write_atomic};
use crate::error::{not_found, refused};
use crate::paths::extract_outlines;
use crate::setting::LayoutText;
use rendom_core::math::Vec3;
use rendom_core::{Column, Digest, Error, Table, random};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Schema identifier matching `docs/ARCHITECTURE.md` section 4 (`rendom.table/1`).
pub const TABLE_SCHEMA: &str = "rendom.table/1";

/// Where points are spread on the lettering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointPlacement {
    /// Even blue-noise / Poisson-disk points filling the interior of every letter.
    Interior,
    /// Even arc-length points walking the exact outline of every letter.
    Outline,
}

/// Provenance block inside a `rendom.table/1` file (matches `rendom_scene::TableMaker`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointTableMaker {
    /// Generator name (`"rendom-letters"`).
    pub script: String,
    /// Deterministic parameters used to generate the points.
    #[serde(default)]
    pub parameters: BTreeMap<String, serde_json::Value>,
    /// SHA-256 digest of inputs (font + spec + placement).
    pub digest: Digest,
}

/// External table file in exact `rendom.table/1` format (`docs/ARCHITECTURE.md`, section 4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointTableFile {
    /// [`TABLE_SCHEMA`].
    pub schema: String,
    /// Generator provenance.
    pub maker: PointTableMaker,
    /// `rendom_core::Table` holding `id`, `seed`, `rest_place`, `rest_radius`, `colour`,
    /// `glyph`, `line`, and `edge_distance`.
    pub columns: Table,
}

impl PointTableFile {
    /// Canonical deterministic JSON bytes.
    pub fn to_json_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("PointTableFile serializes cleanly")
    }

    /// Writes `<dir>/<stem>.<digest8>.json` atomically via `rendom_files::replace`.
    pub fn save_in(&self, dir: &Path, stem: &str) -> Result<SavedFile, Error> {
        let bytes = self.to_json_bytes();
        let digest = Digest::of(&bytes);
        let short = &digest.to_string()[..8];
        let path = dir.join(format!("{stem}.{short}.json"));
        write_atomic(&path, &bytes)?;
        Ok(SavedFile { path, digest })
    }

    /// Loads and validates a `rendom.table/1` point table from disk.
    pub fn load(path: &Path, expected_digest: Option<Digest>) -> Result<Self, Error> {
        let shown = path.to_string_lossy().replace('\\', "/");
        let bytes = std::fs::read(path).map_err(|err| {
            not_found(
                "letters.io",
                format!("cannot read point table \"{shown}\": {err}"),
                "check the point table path",
            )
        })?;
        if let Some(expected) = expected_digest {
            let actual = Digest::of(&bytes);
            if actual != expected {
                return Err(refused(
                    "letters.digest_mismatch",
                    format!("point table \"{shown}\" digest {actual} != expected {expected}"),
                    "rebake the point table or update the expected digest",
                ));
            }
        }
        let parsed: Self = serde_json::from_slice(&bytes).map_err(|err| {
            refused(
                "letters.format",
                format!("invalid point table \"{shown}\": {err}"),
                "rebake the point table with rendom-letters",
            )
        })?;
        if parsed.schema != TABLE_SCHEMA {
            return Err(refused(
                "letters.format",
                format!(
                    "point table \"{shown}\" has schema \"{}\"; expected \"{TABLE_SCHEMA}\"",
                    parsed.schema
                ),
                "rebake the point table with the current engine",
            ));
        }
        if let Some(err) = Error::all(parsed.columns.check_points()) {
            return Err(err);
        }
        Ok(parsed)
    }
}

/// Generates evenly distributed points inside the letters or along their outlines,
/// packaged as a valid `rendom.table/1` table with `id` and `seed`.
pub fn generate_points(
    layout: &LayoutText,
    layer: &DistanceLayer,
    placement: PointPlacement,
) -> Result<PointTableFile, Error> {
    let h_m = layout.spec.height;
    let spacing = (h_m * (layout.spec.settings.fine.point_spacing * 0.01)).max(1e-4);
    let radius = (spacing * 0.34).max(1e-4);
    let weight_offset = layout.spec.settings.weight_offset_m(h_m);

    // Deterministic base seed derived strictly from input digest and placement.
    let placement_tag = match placement {
        PointPlacement::Interior => "interior",
        PointPlacement::Outline => "outline",
    };
    let maker_digest = Digest::of_parts([
        ("input", layout.input_digest.0.as_slice()),
        ("placement", placement_tag.as_bytes()),
    ]);
    let base_seed = u32::from_le_bytes(maker_digest.0[0..4].try_into().unwrap());

    let mut places: Vec<Vec3> = Vec::new();
    let mut radii: Vec<f32> = Vec::new();
    let mut colours: Vec<Vec3> = Vec::new();
    let mut glyph_col: Vec<u32> = Vec::new();
    let mut line_col: Vec<u32> = Vec::new();
    let mut edge_dist: Vec<f32> = Vec::new();

    match placement {
        PointPlacement::Interior => {
            sample_interior_poisson(
                layout,
                layer,
                spacing,
                radius,
                weight_offset,
                base_seed,
                &mut places,
                &mut radii,
                &mut colours,
                &mut glyph_col,
                &mut line_col,
                &mut edge_dist,
            );
        }
        PointPlacement::Outline => {
            sample_outline_uniform(
                layout,
                spacing,
                radius,
                &mut places,
                &mut radii,
                &mut colours,
                &mut glyph_col,
                &mut line_col,
                &mut edge_dist,
            );
        }
    }

    if places.is_empty() {
        return Err(refused(
            "letters.no_points",
            "point sampling produced zero points for the given spacing".to_owned(),
            "reduce fine.point_spacing or increase letter height",
        ));
    }

    let count = places.len();
    let ids: Vec<u32> = (0..count as u32).collect();
    let seeds: Vec<u32> = ids
        .iter()
        .map(|&id| random::of_element(base_seed ^ id.wrapping_mul(0x9e37_79b9), 0))
        .collect();

    let table = Table::default()
        .with("id", Column::U32(ids))
        .with("seed", Column::U32(seeds))
        .with("rest_place", Column::Vec3(places))
        .with("rest_radius", Column::F32(radii))
        .with("colour", Column::Vec3(colours))
        .with("glyph", Column::U32(glyph_col))
        .with("line", Column::U32(line_col))
        .with("edge_distance", Column::F32(edge_dist));

    if let Some(err) = Error::all(table.check_points()) {
        return Err(err);
    }

    let mut parameters = BTreeMap::new();
    parameters.insert("placement".to_owned(), serde_json::json!(placement_tag));
    parameters.insert("height_m".to_owned(), serde_json::json!(h_m));
    parameters.insert("spacing_m".to_owned(), serde_json::json!(spacing));
    parameters.insert("font_name".to_owned(), serde_json::json!(layout.font.name));
    parameters.insert(
        "font_digest".to_owned(),
        serde_json::json!(layout.font.digest.to_string()),
    );

    Ok(PointTableFile {
        schema: TABLE_SCHEMA.to_owned(),
        maker: PointTableMaker {
            script: "rendom-letters".to_owned(),
            parameters,
            digest: maker_digest,
        },
        columns: table,
    })
}

/// Deterministic blue-noise / Poisson-disk interior sampling using `rendom_core::random` and a
/// spatial hash grid (minimum pairwise spacing >= `0.78 * spacing`, no clumping or regular rows).
#[allow(clippy::too_many_arguments)]
fn sample_interior_poisson(
    layout: &LayoutText,
    layer: &DistanceLayer,
    spacing: f32,
    radius: f32,
    weight_offset: f32,
    base_seed: u32,
    places: &mut Vec<Vec3>,
    radii: &mut Vec<f32>,
    colours: &mut Vec<Vec3>,
    glyph_col: &mut Vec<u32>,
    line_col: &mut Vec<u32>,
    edge_dist: &mut Vec<f32>,
) {
    let min_dist = spacing * 0.78;
    let min_dist_sq = min_dist * min_dist;
    let cell_size = min_dist / std::f32::consts::SQRT_2;

    let [min_x, min_z, max_x, max_z] = layout.bounds;
    let cols = (((max_x - min_x) / cell_size).ceil() as usize).max(1) + 2;
    let rows = (((max_z - min_z) / cell_size).ceil() as usize).max(1) + 2;
    let mut grid: Vec<Option<usize>> = vec![None; cols * rows];

    let grid_coords = |x: f32, z: f32| -> (usize, usize) {
        let cx = (((x - min_x) / cell_size).floor() as isize).clamp(0, cols as isize - 1) as usize;
        let cz = (((z - min_z) / cell_size).floor() as isize).clamp(0, rows as isize - 1) as usize;
        (cx, cz)
    };

    // Stratified jittered candidates in a deterministic shuffled order, filtered by Poisson disk.
    let step = spacing * 0.55;
    let nx = (((max_x - min_x) / step).ceil() as u32).max(1);
    let nz = (((max_z - min_z) / step).ceil() as u32).max(1);
    let total_cells = nx as usize * nz as usize;

    // Deterministic permutation via coprime stride so acceptance order is isotropic.
    let stride = coprime_stride(total_cells);
    for k in 0..total_cells {
        let cell_idx = (k * stride) % total_cells;
        let ix = (cell_idx % nx as usize) as u32;
        let iz = (cell_idx / nx as usize) as u32;

        let h0 = random::of_element(base_seed, cell_idx as u32 * 2);
        let h1 = random::of_element(base_seed, cell_idx as u32 * 2 + 1);
        let x = min_x + (ix as f32 + random::unit(h0)) * step;
        let z = min_z + (iz as f32 + random::unit(h1)) * step;

        let d = layer.sample_sharp(x, z) - weight_offset;
        if d > -spacing * 0.12 {
            continue;
        }

        let (gx, gz) = grid_coords(x, z);
        let mut too_close = false;
        let x0 = gx.saturating_sub(2);
        let x1 = (gx + 2).min(cols - 1);
        let z0 = gz.saturating_sub(2);
        let z1 = (gz + 2).min(rows - 1);
        'neighbor: for nz_i in z0..=z1 {
            for nx_i in x0..=x1 {
                if let Some(other_idx) = grid[nz_i * cols + nx_i] {
                    let o = places[other_idx];
                    let dx = x - o[0];
                    let dz = z - o[2];
                    if dx * dx + dz * dz < min_dist_sq {
                        too_close = true;
                        break 'neighbor;
                    }
                }
            }
        }
        if too_close {
            continue;
        }

        let (line_i, glyph_i) = nearest_glyph_indices(layout, x, z);
        let new_idx = places.len();
        grid[gz * cols + gx] = Some(new_idx);
        places.push([x, 0.0, z]);
        radii.push(radius);
        colours.push([1.0, 1.0, 1.0]);
        glyph_col.push(glyph_i);
        line_col.push(line_i);
        edge_dist.push(-d);
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_outline_uniform(
    layout: &LayoutText,
    spacing: f32,
    radius: f32,
    places: &mut Vec<Vec3>,
    radii: &mut Vec<f32>,
    colours: &mut Vec<Vec3>,
    glyph_col: &mut Vec<u32>,
    line_col: &mut Vec<u32>,
    edge_dist: &mut Vec<f32>,
) {
    let outlines = extract_outlines(layout);
    for stroke in &outlines.strokes {
        if stroke.length < 1e-6 {
            continue;
        }
        let n = ((stroke.length / spacing).round() as usize).max(3);
        let actual_step = stroke.length / n as f32;
        for i in 0..n {
            let s = i as f32 * actual_step;
            if let Some(pt) = stroke.sample_at(s) {
                places.push([pt.at[0], 0.0, pt.at[1]]);
                radii.push(radius);
                colours.push([1.0, 1.0, 1.0]);
                glyph_col.push(stroke.glyph);
                line_col.push(stroke.line);
                edge_dist.push(0.0);
            }
        }
    }
}

/// Evaluates the pure fall-apart-and-return motion of a point table at normalized time `t in [0, 1]`.
///
/// - At `t <= 0.0` and `t >= 1.0`: returns **exact bit-for-bit** `rest_place` for every point.
/// - Around `t = 0.5`: points drift apart smoothly along deterministic per-seed trajectories
///   (outward burst, swirl, and gentle gravity sag) by up to `spread_m` metres, then reassemble
///   cleanly back to their exact rest positions.
pub fn scatter_and_return(table: &Table, progress: f32, spread_m: f32) -> Result<Vec<Vec3>, Error> {
    if let Some(err) = Error::all(table.check_points()) {
        return Err(err);
    }
    let rest = table.vec3s("rest_place").unwrap_or_default();
    let seeds = table.u32s("seed");
    let ids = table.u32s("id").unwrap_or_default();

    let t = progress.clamp(0.0, 1.0);
    // Exact rest endpoints: bit-for-bit identical to `rest_place`.
    if t == 0.0 || t == 1.0 {
        return Ok(rest.to_vec());
    }

    // Smooth bell envelope: 0 at t=0, 1 at t=0.5, 0 at t=1.
    let s = (std::f32::consts::PI * t).sin();
    let env = s * s;

    let mut out = Vec::with_capacity(rest.len());
    for (i, &p) in rest.iter().enumerate() {
        let seed = seeds.map(|v| v[i]).unwrap_or(ids[i]);
        let u0 = random::unit(random::of_element(seed, 0));
        let u1 = random::unit(random::of_element(seed, 1));
        let u2 = random::unit(random::of_element(seed, 2));
        let u3 = random::unit(random::of_element(seed, 3));

        // Per-point phase lag so letters unravel organically, while still reaching 0 at t=0 and t=1.
        let local_env = env.powf(0.8 + 0.6 * u3);
        let angle = u0 * std::f32::consts::TAU;
        let radial = spread_m * (0.35 + 0.65 * u1);
        let depth = spread_m * (u2 - 0.5) * 0.9;
        let gravity = -spread_m * 0.45 * local_env * local_env;

        out.push([
            p[0] + angle.cos() * radial * local_env,
            p[1] + depth * local_env,
            p[2] + angle.sin() * radial * local_env + gravity,
        ]);
    }
    Ok(out)
}

fn nearest_glyph_indices(layout: &LayoutText, x: f32, z: f32) -> (u32, u32) {
    let mut best_d = f32::INFINITY;
    let mut best = (0u32, 0u32);
    for g in &layout.glyphs {
        let Some(b) = g.ink_bounds else { continue };
        let dx = (b[0] - x).max(0.0).max(x - b[2]);
        let dz = (b[1] - z).max(0.0).max(z - b[3]);
        let d = dx * dx + dz * dz;
        if d < best_d {
            best_d = d;
            best = (g.line, g.glyph_in_line);
        }
    }
    best
}

fn coprime_stride(n: usize) -> usize {
    if n <= 2 {
        return 1;
    }
    let mut cand = ((n as f64) * 0.618_033_988_75).round() as usize;
    cand = cand.clamp(1, n - 1);
    while gcd(cand, n) != 1 {
        cand = if cand + 1 < n { cand + 1 } else { 1 };
    }
    cand
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}
