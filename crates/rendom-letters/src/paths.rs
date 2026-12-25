//! Ordered outline and centre-line paths (`rendom.paths/1`).
//!
//! **The `PathSet` / `StrokePath` / `PathPoint` types defined here are the shared path contract
//! also consumed by the upcoming ink task.**
//!
//! - Outlines are closed contours ordered top-to-bottom by line, left-to-right by glyph, outer
//!   contours before inner holes, starting near the top-left of each loop.
//! - Centre lines are extracted from outline-only fonts via Zhang-Suen topology-preserving
//!   thinning, spur pruning, smooth junction continuation, and exact inscribed-radius measurement.
//! - Every `PathSet` carries a transparent [`PathQuality`] report stating honestly how closely
//!   extracted centre lines reconstruct the outline font.
//! - [`PathSet::prefix_at`] is a pure function of progress `t in [0, 1]`, so any frame asked alone
//!   produces the exact same stroke geometry.

use crate::distance::{DistanceLayer, ExactOutlineOracle, SavedFile, write_atomic};
use crate::error::{not_found, refused};
use crate::setting::{LayoutText, PlacedGlyph};
use rendom_core::{Digest, Error};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

/// Schema identifier for baked RENDOM path files.
pub const PATHS_SCHEMA: &str = "rendom.paths/1";

/// Whether a path set represents glyph boundary outlines or single-stroke centre lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathKind {
    /// Closed glyph boundary contours.
    Outline,
    /// Single-stroke skeleton / centre lines following the middle of each stroke.
    CentreLine,
}

/// One sample point along a stroke, in object-space metres (`[x, z]`, X right, Z up).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PathPoint {
    /// Position `[x, z]` in metres in the lettering's own plane (`y = 0`).
    pub at: [f32; 2],
    /// Cumulative arc length along this stroke from its start, in metres.
    pub distance: f32,
    /// Local half-width of the stroke in metres (true interior SDF radius for centre lines;
    /// `0.0` for zero-width outline paths).
    pub radius: f32,
}

/// One continuous stroke in hand-writing order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrokePath {
    /// Stable stroke identifier (`0, 1, 2, ...`).
    pub id: u32,
    /// Zero-based line index (top to bottom).
    pub line: u32,
    /// Zero-based glyph index on that line (left to right).
    pub glyph: u32,
    /// Zero-based stroke index within that glyph (hand order: main body before crossbars/dots).
    pub stroke: u32,
    /// `true` for a closed loop, `false` for an open stroke.
    pub closed: bool,
    /// Total arc length of this stroke in metres.
    pub length: f32,
    /// Cumulative arc length before this stroke starts in the whole [`PathSet`].
    pub start_length: f32,
    /// Ordered points along the stroke from start to end.
    pub points: Vec<PathPoint>,
}

impl StrokePath {
    /// Samples the stroke position and radius at arc length `s` (clamped to `[0, self.length]`).
    pub fn sample_at(&self, s: f32) -> Option<PathPoint> {
        let first = *self.points.first()?;
        if self.points.len() == 1 || s <= 0.0 {
            return Some(first);
        }
        let last = *self.points.last()?;
        if s >= self.length {
            return Some(last);
        }
        for pair in self.points.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if s <= b.distance {
                let span = (b.distance - a.distance).max(1e-8);
                let u = ((s - a.distance) / span).clamp(0.0, 1.0);
                return Some(PathPoint {
                    at: [
                        a.at[0] + (b.at[0] - a.at[0]) * u,
                        a.at[1] + (b.at[1] - a.at[1]) * u,
                    ],
                    distance: s,
                    radius: a.radius + (b.radius - a.radius) * u,
                });
            }
        }
        Some(last)
    }

    /// Returns the prefix of this stroke up to arc length `max_len` (pure, deterministic).
    pub fn prefix(&self, max_len: f32) -> Option<StrokePath> {
        if max_len <= 0.0 || self.points.is_empty() {
            return None;
        }
        if max_len >= self.length {
            return Some(self.clone());
        }
        let mut pts = Vec::new();
        for &pt in &self.points {
            if pt.distance <= max_len {
                pts.push(pt);
            } else {
                break;
            }
        }
        if let Some(tip) = self.sample_at(max_len) {
            let needs_tip = pts
                .last()
                .is_none_or(|p| (p.distance - tip.distance).abs() > 1e-6);
            if needs_tip {
                pts.push(tip);
            }
        }
        if pts.len() < 2 {
            return None;
        }
        Some(StrokePath {
            id: self.id,
            line: self.line,
            glyph: self.glyph,
            stroke: self.stroke,
            closed: false,
            length: max_len,
            start_length: self.start_length,
            points: pts,
        })
    }
}

/// Honest quality report for extracted paths, especially centre lines from outline-only fonts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathQuality {
    /// `true` when centre lines were inferred from outlines rather than authored single-stroke data.
    pub inferred_from_outlines: bool,
    /// Intersection-over-union (`0..=1`) between the swept centre-line strokes and the true font
    /// interior (`1.0` for exact outlines).
    pub coverage_iou: f32,
    /// Number of skeleton junctions resolved by smooth-angle continuation.
    pub junctions_resolved: u32,
    /// Number of corner/serif skeleton spurs pruned.
    pub spurs_pruned: u32,
    /// Plain-language honesty note describing strengths and known limits.
    pub notes: String,
}

/// Complete ordered path set saved to `<stem>.<digest8>.paths.json` and shared with the ink task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathSet {
    /// [`PATHS_SCHEMA`].
    pub schema: String,
    /// Whether these paths are outlines or centre lines.
    pub kind: PathKind,
    /// SHA-256 digest of the inputs (font + spec) that produced these paths.
    pub input_digest: Digest,
    /// Capital letter height in metres.
    pub cap_height: f32,
    /// Ink bounding box `[min_x, min_z, max_x, max_z]` in metres.
    pub bounds: [f32; 4],
    /// Sum of every stroke's arc length in metres.
    pub total_length: f32,
    /// Honest quality summary.
    pub quality: PathQuality,
    /// Strokes in hand-writing order.
    pub strokes: Vec<StrokePath>,
}

impl PathSet {
    /// Returns the drawn prefix of all strokes at normalized progress `t in [0, 1]`.
    ///
    /// Pure function of `t`: asking for any frame alone returns the exact same strokes.
    pub fn prefix_at(&self, progress: f32) -> Vec<StrokePath> {
        let p = progress.clamp(0.0, 1.0);
        if p <= 0.0 || self.total_length <= 0.0 {
            return Vec::new();
        }
        let target = p * self.total_length;
        let mut out = Vec::new();
        for stroke in &self.strokes {
            if target <= stroke.start_length {
                break;
            }
            let local = target - stroke.start_length;
            if let Some(part) = stroke.prefix(local) {
                out.push(part);
            }
        }
        out
    }

    /// Returns the active pen tip point at normalized progress `t in [0, 1]`.
    pub fn pen_tip_at(&self, progress: f32) -> Option<PathPoint> {
        let p = progress.clamp(0.0, 1.0);
        if p <= 0.0 || self.total_length <= 0.0 {
            return None;
        }
        let target = p * self.total_length;
        for stroke in &self.strokes {
            if target <= stroke.start_length + stroke.length {
                let local = (target - stroke.start_length).clamp(0.0, stroke.length);
                return stroke.sample_at(local);
            }
        }
        self.strokes.last().and_then(|s| s.points.last().copied())
    }

    /// Canonical deterministic JSON bytes (no timestamps, sorted keys).
    pub fn to_json_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("PathSet serializes cleanly")
    }

    /// Writes `<dir>/<stem>.<digest8>.paths.json` atomically via `rendom_files::replace`.
    pub fn save_in(&self, dir: &Path, stem: &str) -> Result<SavedFile, Error> {
        let bytes = self.to_json_bytes();
        let digest = Digest::of(&bytes);
        let short = &digest.to_string()[..8];
        let path = dir.join(format!("{stem}.{short}.paths.json"));
        write_atomic(&path, &bytes)?;
        Ok(SavedFile { path, digest })
    }

    /// Loads and validates a `.paths.json` file, optionally verifying its SHA-256 digest.
    pub fn load(path: &Path, expected_digest: Option<Digest>) -> Result<Self, Error> {
        let shown = path.to_string_lossy().replace('\\', "/");
        let bytes = std::fs::read(path).map_err(|err| {
            not_found(
                "letters.io",
                format!("cannot read paths file \"{shown}\": {err}"),
                "check the paths file path",
            )
        })?;
        if let Some(expected) = expected_digest {
            let actual = Digest::of(&bytes);
            if actual != expected {
                return Err(refused(
                    "letters.digest_mismatch",
                    format!("paths file \"{shown}\" digest {actual} != expected {expected}"),
                    "rebake the paths file or update the expected digest",
                ));
            }
        }
        let parsed: Self = serde_json::from_slice(&bytes).map_err(|err| {
            refused(
                "letters.format",
                format!("invalid paths file \"{shown}\": {err}"),
                "rebake the paths file with rendom-letters",
            )
        })?;
        if parsed.schema != PATHS_SCHEMA {
            return Err(refused(
                "letters.format",
                format!(
                    "paths file \"{shown}\" has schema \"{}\"; expected \"{PATHS_SCHEMA}\"",
                    parsed.schema
                ),
                "rebake the paths file with the current engine",
            ));
        }
        Ok(parsed)
    }
}

/// Extracts exact glyph boundary outlines in hand-writing order (top-to-bottom line, left-to-right
/// glyph, outer contours before inner holes, starting near the top-left of each loop).
pub fn extract_outlines(layout: &LayoutText) -> PathSet {
    let tol = layout.spec.height * (layout.spec.settings.fine.curve_tolerance * 0.01);
    let mut strokes = Vec::new();
    let mut next_id = 0u32;
    let mut start_length = 0.0f32;

    for glyph in &layout.glyphs {
        if glyph.contours.is_empty() {
            continue;
        }
        // Order contours within a glyph: larger outer contours before smaller inner counters,
        // breaking ties top-left to bottom-right.
        let mut items: Vec<(f32, [f32; 2], Vec<[f32; 2]>)> = glyph
            .contours
            .iter()
            .filter_map(|c| {
                let pts = c.flatten(tol);
                if pts.len() < 2 {
                    return None;
                }
                let area = c.signed_area(tol).abs();
                let top_left = pts
                    .iter()
                    .copied()
                    .min_by(|a, b| {
                        let ka = a[0] - 0.6 * a[1];
                        let kb = b[0] - 0.6 * b[1];
                        ka.total_cmp(&kb)
                    })
                    .unwrap();
                Some((area, top_left, pts))
            })
            .collect();

        items.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| (a.1[0] - 0.6 * a.1[1]).total_cmp(&(b.1[0] - 0.6 * b.1[1])))
        });

        for (stroke_idx, (_, _, mut ring)) in items.into_iter().enumerate() {
            // Rotate ring to start at its top-left-most point.
            let start_i = ring
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let ka = a[0] - 0.8 * a[1];
                    let kb = b[0] - 0.8 * b[1];
                    ka.total_cmp(&kb)
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            ring.rotate_left(start_i);
            // Close the ring explicitly by repeating the first point at the end.
            let first = ring[0];
            ring.push(first);

            let (points, length) = build_path_points(&ring, |_| 0.0);
            strokes.push(StrokePath {
                id: next_id,
                line: glyph.line,
                glyph: glyph.glyph_in_line,
                stroke: stroke_idx as u32,
                closed: true,
                length,
                start_length,
                points,
            });
            next_id += 1;
            start_length += length;
        }
    }

    PathSet {
        schema: PATHS_SCHEMA.to_owned(),
        kind: PathKind::Outline,
        input_digest: layout.input_digest,
        cap_height: layout.spec.height,
        bounds: layout.bounds,
        total_length: start_length,
        quality: PathQuality {
            inferred_from_outlines: false,
            coverage_iou: 1.0,
            junctions_resolved: 0,
            spurs_pruned: 0,
            notes: "Exact vector outlines flattened directly from the font curves.".to_owned(),
        },
        strokes,
    }
}

/// Extracts single-stroke centre lines in hand-writing order from an outline-only font.
///
/// Uses local exact-SDF rasterization per glyph, Zhang-Suen topology-preserving thinning,
/// junction-aware spur pruning, smooth-angle stroke chaining, hand-order sorting (main stems
/// first, crossbars and floating dots last; top-to-bottom / left-to-right), and exact SDF
/// half-width radius sampling along every stroke.
pub fn extract_centre_lines(layout: &LayoutText, layer: Option<&DistanceLayer>) -> PathSet {
    let oracle = ExactOutlineOracle::new(layout);
    let h_m = layout.spec.height;
    // Rasterize each glyph locally at ~104 px per capital height for clean medial axis thinning.
    let px_per_h = 104.0f32;
    let cell = h_m / px_per_h;

    let mut strokes = Vec::new();
    let mut next_id = 0u32;
    let mut start_length = 0.0f32;
    let mut total_junctions = 0u32;
    let mut total_spurs = 0u32;

    let mut iou_inter = 0usize;
    let mut iou_union = 0usize;

    for glyph in &layout.glyphs {
        let Some(bb) = glyph.ink_bounds else {
            continue;
        };
        if glyph.contours.is_empty() {
            continue;
        }
        let extracted = extract_glyph_centre_lines(glyph, bb, cell, h_m, layer, &oracle);
        total_junctions += extracted.junctions;
        total_spurs += extracted.spurs_pruned;
        iou_inter += extracted.iou_inter;
        iou_union += extracted.iou_union;

        for (stroke_idx, chain) in extracted.strokes.into_iter().enumerate() {
            let (points, length) = build_path_points(&chain.points, |p| {
                let d = match layer {
                    Some(l) => l.sample_true(p[0], p[1]),
                    None => oracle.signed_distance(p[0], p[1]),
                };
                (-d).max(cell * 0.5)
            });
            if points.len() < 2 || length < 1e-6 {
                continue;
            }
            strokes.push(StrokePath {
                id: next_id,
                line: glyph.line,
                glyph: glyph.glyph_in_line,
                stroke: stroke_idx as u32,
                closed: chain.closed,
                length,
                start_length,
                points,
            });
            next_id += 1;
            start_length += length;
        }
    }

    let coverage_iou = if iou_union > 0 {
        iou_inter as f32 / iou_union as f32
    } else {
        0.0
    };

    let notes = format!(
        "Inferred from outline-only font \"{}\" via Zhang-Suen thinning + spur pruning + \
         turning-angle junction continuation (swept-radius coverage IoU = {:.1}%). \
         Works cleanly on monoline and handwritten brush strokes; inherent outline-font limits: \
         junctions pull slightly toward stroke intersections, sharp terminal corners round to the \
         local half-width radius, and multi-stroke letters use heuristic hand ordering rather than \
         authored pen-tablet trajectories.",
        layout.font.name,
        coverage_iou * 100.0
    );

    PathSet {
        schema: PATHS_SCHEMA.to_owned(),
        kind: PathKind::CentreLine,
        input_digest: layout.input_digest,
        cap_height: h_m,
        bounds: layout.bounds,
        total_length: start_length,
        quality: PathQuality {
            inferred_from_outlines: true,
            coverage_iou,
            junctions_resolved: total_junctions,
            spurs_pruned: total_spurs,
            notes,
        },
        strokes,
    }
}

struct RawStroke {
    points: Vec<[f32; 2]>,
    closed: bool,
    is_dot_or_mark: bool,
    is_crossbar: bool,
    sort_x: f32,
    sort_z: f32,
}

struct GlyphCentreResult {
    strokes: Vec<RawStroke>,
    junctions: u32,
    spurs_pruned: u32,
    iou_inter: usize,
    iou_union: usize,
}

fn extract_glyph_centre_lines(
    glyph: &PlacedGlyph,
    bb: [f32; 4],
    cell: f32,
    cap_h: f32,
    layer: Option<&DistanceLayer>,
    oracle: &ExactOutlineOracle,
) -> GlyphCentreResult {
    let pad = 3;
    let w = (((bb[2] - bb[0]) / cell).ceil() as usize + 2 * pad).clamp(8, 320);
    let h = (((bb[3] - bb[1]) / cell).ceil() as usize + 2 * pad).clamp(8, 320);
    let origin_x = bb[0] - pad as f32 * cell;
    let origin_z = bb[1] - pad as f32 * cell;

    // 1. Build binary interior mask & exact interior radius map for this glyph alone.
    let single_glyph_layout = single_glyph_contours_test(glyph);
    let mut mask = vec![false; w * h];
    let mut radius_grid = vec![0.0f32; w * h];
    for y in 0..h {
        let z = origin_z + (y as f32 + 0.5) * cell;
        for x in 0..w {
            let wx = origin_x + (x as f32 + 0.5) * cell;
            if single_glyph_layout.contains(wx, z) {
                mask[y * w + x] = true;
                let d = match layer {
                    Some(l) => l.sample_true(wx, z),
                    None => oracle.signed_distance(wx, z),
                };
                radius_grid[y * w + x] = (-d).max(cell * 0.5);
            }
        }
    }

    // 2. Zhang-Suen topology-preserving thinning -> 1-pixel 8-connected medial axis.
    let mut skel = mask.clone();
    zhang_suen_thin(&mut skel, w, h);

    // 3. Decompose skeleton into connected components, prune short corner spurs, and chain smooth
    //    strokes across junctions.
    let (mut raw_strokes, junctions, spurs_pruned) = skeleton_to_strokes(
        &skel,
        &radius_grid,
        w,
        h,
        origin_x,
        origin_z,
        cell,
        bb,
        cap_h,
    );

    // Fallback for tiny punctuation (periods, apostrophe dots) whose thinned skeleton collapsed
    // to a single pixel: emit a short vertical stroke at the component centroid.
    if raw_strokes.is_empty() {
        let mut sx = 0.0f32;
        let mut sz = 0.0f32;
        let mut count = 0usize;
        for y in 0..h {
            for x in 0..w {
                if mask[y * w + x] {
                    sx += origin_x + (x as f32 + 0.5) * cell;
                    sz += origin_z + (y as f32 + 0.5) * cell;
                    count += 1;
                }
            }
        }
        if count > 0 {
            let cx = sx / count as f32;
            let cz = sz / count as f32;
            let half = (bb[3] - bb[1]).max(cell) * 0.25;
            raw_strokes.push(RawStroke {
                points: vec![[cx, cz + half], [cx, cz - half]],
                closed: false,
                is_dot_or_mark: true,
                is_crossbar: false,
                sort_x: cx,
                sort_z: cz,
            });
        }
    }

    // 4. Sort strokes in hand-writing order:
    //    main body strokes first (left-to-right, top-to-bottom), then crossbars, then floating dots.
    raw_strokes.sort_by(|a, b| {
        a.is_dot_or_mark
            .cmp(&b.is_dot_or_mark)
            .then_with(|| a.is_crossbar.cmp(&b.is_crossbar))
            .then_with(|| (a.sort_x - 0.35 * a.sort_z).total_cmp(&(b.sort_x - 0.35 * b.sort_z)))
    });

    // 5. Measure honest swept-radius coverage IoU against the glyph's true interior mask.
    let mut iou_inter = 0usize;
    let mut iou_union = 0usize;
    // Collect sampled capsules (p0, p1, r0, r1) from the extracted strokes.
    let mut segs: Vec<([f32; 2], [f32; 2], f32)> = Vec::new();
    for st in &raw_strokes {
        for pair in st.points.windows(2) {
            let mid = [
                0.5 * (pair[0][0] + pair[1][0]),
                0.5 * (pair[0][1] + pair[1][1]),
            ];
            let d = match layer {
                Some(l) => l.sample_true(mid[0], mid[1]),
                None => oracle.signed_distance(mid[0], mid[1]),
            };
            let r = (-d).max(cell * 0.6);
            segs.push((pair[0], pair[1], r));
        }
    }
    for y in 0..h {
        let z = origin_z + (y as f32 + 0.5) * cell;
        for x in 0..w {
            let wx = origin_x + (x as f32 + 0.5) * cell;
            let truth = mask[y * w + x];
            let covered = segs.iter().any(|&(a, b, r)| {
                let d = point_seg_dist([wx, z], a, b);
                d <= r * 1.05
            });
            if truth && covered {
                iou_inter += 1;
            }
            if truth || covered {
                iou_union += 1;
            }
        }
    }

    GlyphCentreResult {
        strokes: raw_strokes,
        junctions,
        spurs_pruned,
        iou_inter,
        iou_union,
    }
}

struct LocalGlyphMask {
    edges: Vec<([f32; 2], [f32; 2], f32, f32)>,
}

impl LocalGlyphMask {
    fn contains(&self, x: f32, z: f32) -> bool {
        let mut winding = 0i32;
        for &(a, b, min_z, max_z) in &self.edges {
            if z < min_z || z > max_z {
                continue;
            }
            if a[1] <= z {
                if b[1] > z && ((b[0] - a[0]) * (z - a[1]) - (x - a[0]) * (b[1] - a[1])) > 0.0 {
                    winding += 1;
                }
            } else if b[1] <= z && ((b[0] - a[0]) * (z - a[1]) - (x - a[0]) * (b[1] - a[1])) < 0.0 {
                winding -= 1;
            }
        }
        winding != 0
    }
}

fn single_glyph_contours_test(glyph: &PlacedGlyph) -> LocalGlyphMask {
    let mut edges = Vec::new();
    for c in &glyph.contours {
        let pts = c.flatten(0.0008);
        if pts.len() < 2 {
            continue;
        }
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            edges.push((a, b, a[1].min(b[1]), a[1].max(b[1])));
        }
    }
    LocalGlyphMask { edges }
}

/// Standard Zhang-Suen (1984) 8-connected binary thinning algorithm.
fn zhang_suen_thin(grid: &mut [bool], w: usize, h: usize) {
    let mut to_clear = Vec::new();
    loop {
        let mut changed = false;
        for step in 0..2 {
            to_clear.clear();
            for y in 1..(h - 1) {
                for x in 1..(w - 1) {
                    let idx = y * w + x;
                    if !grid[idx] {
                        continue;
                    }
                    // Clockwise neighbors starting at North (p2..p9).
                    let p2 = grid[(y - 1) * w + x];
                    let p3 = grid[(y - 1) * w + (x + 1)];
                    let p4 = grid[y * w + (x + 1)];
                    let p5 = grid[(y + 1) * w + (x + 1)];
                    let p6 = grid[(y + 1) * w + x];
                    let p7 = grid[(y + 1) * w + (x - 1)];
                    let p8 = grid[y * w + (x - 1)];
                    let p9 = grid[(y - 1) * w + (x - 1)];

                    let n = usize::from(p2)
                        + usize::from(p3)
                        + usize::from(p4)
                        + usize::from(p5)
                        + usize::from(p6)
                        + usize::from(p7)
                        + usize::from(p8)
                        + usize::from(p9);
                    if !(2..=6).contains(&n) {
                        continue;
                    }
                    let ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2];
                    let transitions = ring.windows(2).filter(|w| !w[0] && w[1]).count();
                    if transitions != 1 {
                        continue;
                    }
                    let cond = if step == 0 {
                        !(p2 && p4 && p6) && !(p4 && p6 && p8)
                    } else {
                        !(p2 && p4 && p8) && !(p2 && p6 && p8)
                    };
                    if cond {
                        to_clear.push(idx);
                    }
                }
            }
            if !to_clear.is_empty() {
                changed = true;
                for &idx in &to_clear {
                    grid[idx] = false;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

const NEIGHBORS8: [(isize, isize); 8] = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
];

fn neighbors8(skel: &[bool], w: usize, h: usize, x: usize, y: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (dx, dy) in NEIGHBORS8 {
        let nx = x as isize + dx;
        let ny = y as isize + dy;
        if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
            let ux = nx as usize;
            let uy = ny as usize;
            if skel[uy * w + ux] {
                out.push((ux, uy));
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn skeleton_to_strokes(
    skel_in: &[bool],
    radius_grid: &[f32],
    w: usize,
    h: usize,
    origin_x: f32,
    origin_z: f32,
    cell: f32,
    glyph_bb: [f32; 4],
    cap_h: f32,
) -> (Vec<RawStroke>, u32, u32) {
    let mut skel = skel_in.to_vec();
    let mut spurs_pruned = 0u32;

    // Prune short terminal spurs attached to junctions (classic corner artifact of thinning).
    loop {
        let mut pruned_any = false;
        let mut endpoints = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if skel[y * w + x] && neighbors8(&skel, w, h, x, y).len() == 1 {
                    endpoints.push((x, y));
                }
            }
        }
        for (ex, ey) in endpoints {
            if !skel[ey * w + ex] {
                continue;
            }
            let mut chain = vec![(ex, ey)];
            let mut prev = (ex, ey);
            let mut curr = match neighbors8(&skel, w, h, ex, ey).first() {
                Some(&n) => n,
                None => continue,
            };
            let mut hit_junction = false;
            let mut len_m =
                ((curr.0 as f32 - prev.0 as f32).hypot(curr.1 as f32 - prev.1 as f32)) * cell;
            while chain.len() < 40 {
                let nb = neighbors8(&skel, w, h, curr.0, curr.1);
                if nb.len() >= 3 {
                    hit_junction = true;
                    break;
                }
                chain.push(curr);
                if nb.len() <= 1 {
                    break;
                }
                let next = if nb[0] == prev { nb[1] } else { nb[0] };
                len_m +=
                    ((next.0 as f32 - curr.0 as f32).hypot(next.1 as f32 - curr.1 as f32)) * cell;
                prev = curr;
                curr = next;
            }
            if hit_junction {
                let j_radius = radius_grid[curr.1 * w + curr.0].max(cell);
                if len_m < j_radius * 1.45 {
                    for (px, py) in chain {
                        skel[py * w + px] = false;
                    }
                    spurs_pruned += 1;
                    pruned_any = true;
                }
            }
        }
        if !pruned_any {
            break;
        }
    }

    // Build graph of skeleton pixels -> extract pixel chains between nodes (deg != 2) and loops.
    let mut is_node = vec![false; w * h];
    let mut junctions = 0u32;
    for y in 0..h {
        for x in 0..w {
            if skel[y * w + x] {
                let deg = neighbors8(&skel, w, h, x, y).len();
                if deg != 2 {
                    is_node[y * w + x] = true;
                    if deg >= 3 {
                        junctions += 1;
                    }
                }
            }
        }
    }

    // Trace every undirected edge (chain of pixels between two nodes, or pure degree-2 loop).
    let mut visited_edge: BTreeMap<((usize, usize), (usize, usize)), bool> = BTreeMap::new();
    let edge_key = |a: (usize, usize), b: (usize, usize)| if a <= b { (a, b) } else { (b, a) };

    let mut chains: Vec<(Vec<(usize, usize)>, bool)> = Vec::new();

    for y in 0..h {
        for x in 0..w {
            if !is_node[y * w + x] {
                continue;
            }
            for nb in neighbors8(&skel, w, h, x, y) {
                let k = edge_key((x, y), nb);
                if visited_edge.contains_key(&k) {
                    continue;
                }
                let mut chain = vec![(x, y), nb];
                visited_edge.insert(k, true);
                let mut prev = (x, y);
                let mut curr = nb;
                while !is_node[curr.1 * w + curr.0] {
                    let nbs = neighbors8(&skel, w, h, curr.0, curr.1);
                    let Some(&next) = nbs.iter().find(|&&p| p != prev) else {
                        break;
                    };
                    let ek = edge_key(curr, next);
                    if visited_edge.contains_key(&ek) {
                        break;
                    }
                    visited_edge.insert(ek, true);
                    chain.push(next);
                    prev = curr;
                    curr = next;
                }
                chains.push((chain, false));
            }
        }
    }

    // Also trace pure degree-2 closed loops (like 'o', 'O', '0').
    let mut visited_px = vec![false; w * h];
    for (chain, _) in &chains {
        for &(x, y) in chain {
            visited_px[y * w + x] = true;
        }
    }
    for y in 0..h {
        for x in 0..w {
            if !skel[y * w + x] || visited_px[y * w + x] {
                continue;
            }
            let mut loop_pts = Vec::new();
            let mut q = VecDeque::new();
            q.push_back((x, y));
            visited_px[y * w + x] = true;
            let mut curr = (x, y);
            loop_pts.push(curr);
            loop {
                let nbs = neighbors8(&skel, w, h, curr.0, curr.1);
                if let Some(&next) = nbs.iter().find(|&&(nx, ny)| !visited_px[ny * w + nx]) {
                    visited_px[ny_idx(next)] = true;
                    fn ny_idx(p: (usize, usize)) -> usize {
                        let _ = p;
                        0
                    }
                    let _ = ny_idx;
                    visited_px[next.1 * w + next.0] = true;
                    loop_pts.push(next);
                    curr = next;
                } else {
                    break;
                }
            }
            if loop_pts.len() >= 3 {
                chains.push((loop_pts, true));
            }
        }
    }

    // Merge chains across junctions by smoothest turning angle (closest to 180 deg continuation).
    let merged = merge_chains_smoothly(chains);

    // Convert pixel chains to smoothed world-metre strokes with hand direction and role tags.
    let to_world = |(px, py): (usize, usize)| {
        [
            origin_x + (px as f32 + 0.5) * cell,
            origin_z + (py as f32 + 0.5) * cell,
        ]
    };

    let glyph_h = (glyph_bb[3] - glyph_bb[1]).max(cell);
    let mut raw = Vec::new();
    for (px_chain, closed) in merged {
        let mut pts: Vec<[f32; 2]> = px_chain.into_iter().map(to_world).collect();
        if pts.len() < 2 {
            continue;
        }
        pts = smooth_and_simplify(&pts, closed, cell * 0.45);
        if pts.len() < 2 {
            continue;
        }

        if closed {
            // Start closed loops near top-right/top (~65 deg) and go counter-clockwise (natural 'o'/'a'/'c').
            orient_closed_loop_hand_order(&mut pts);
            let first = pts[0];
            pts.push(first);
        } else {
            // Orient open strokes in natural writing direction:
            // mostly horizontal -> left-to-right; mostly vertical/diagonal -> top-to-bottom.
            let a = pts[0];
            let b = *pts.last().unwrap();
            let dx = b[0] - a[0];
            let dz = b[1] - a[1];
            let should_reverse = if dx.abs() > dz.abs() * 1.15 {
                dx < 0.0
            } else {
                dz > 0.0
            };
            if should_reverse {
                pts.reverse();
            }
        }

        let (mut min_x, mut min_z, mut max_x, mut max_z) = (
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        );
        for p in &pts {
            min_x = min_x.min(p[0]);
            min_z = min_z.min(p[1]);
            max_x = max_x.max(p[0]);
            max_z = max_z.max(p[1]);
        }
        let span_x = max_x - min_x;
        let span_z = max_z - min_z;
        let total_len: f32 = pts
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
            .sum();

        // Detect floating dots/diacritics (small high marks like the dot of 'i'/'j'/'ё').
        let is_dot_or_mark =
            !closed && total_len < cap_h * 0.22 && min_z > glyph_bb[1] + glyph_h * 0.55;
        // Detect horizontal crossbars (like the bar of 't', 'f', 'H', 'A').
        let is_crossbar = !closed
            && !is_dot_or_mark
            && span_x > span_z * 2.2
            && span_z < cap_h * 0.18
            && min_z > glyph_bb[1] + glyph_h * 0.25;

        let start = pts[0];
        raw.push(RawStroke {
            points: pts,
            closed,
            is_dot_or_mark,
            is_crossbar,
            sort_x: start[0],
            sort_z: start[1],
        });
    }

    (raw, junctions, spurs_pruned)
}

fn merge_chains_smoothly(
    mut chains: Vec<(Vec<(usize, usize)>, bool)>,
) -> Vec<(Vec<(usize, usize)>, bool)> {
    // Greedily merge open chains meeting at the same junction pixel with turning angle < 48 deg.
    let cos_min = 48.0f32.to_radians().cos();
    loop {
        let mut best_pair: Option<(usize, bool, usize, bool, f32)> = None;
        for i in 0..chains.len() {
            if chains[i].1 || chains[i].0.len() < 2 {
                continue;
            }
            for j in (i + 1)..chains.len() {
                if chains[j].1 || chains[j].0.len() < 2 {
                    continue;
                }
                let ends_i = [
                    (false, chains[i].0[0]),
                    (true, *chains[i].0.last().unwrap()),
                ];
                let ends_j = [
                    (false, chains[j].0[0]),
                    (true, *chains[j].0.last().unwrap()),
                ];
                for &(at_end_i, pi) in &ends_i {
                    for &(at_end_j, pj) in &ends_j {
                        let dist = ((pi.0 as isize - pj.0 as isize).abs())
                            .max((pi.1 as isize - pj.1 as isize).abs());
                        if dist > 1 {
                            continue;
                        }
                        let dir_i = chain_end_dir(&chains[i].0, at_end_i);
                        let dir_j = chain_end_dir(&chains[j].0, at_end_j);
                        // Outgoing direction of i should align with opposite of outgoing direction of j.
                        let align = -(dir_i[0] * dir_j[0] + dir_i[1] * dir_j[1]);
                        if align > cos_min && best_pair.is_none_or(|(_, _, _, _, b)| align > b) {
                            best_pair = Some((i, at_end_i, j, at_end_j, align));
                        }
                    }
                }
            }
        }
        let Some((i, at_end_i, j, at_end_j, _)) = best_pair else {
            break;
        };
        let (mut cj, _) = chains.remove(j);
        let (ci, _) = &mut chains[i];
        if !at_end_i {
            ci.reverse();
        }
        if at_end_j {
            cj.reverse();
        }
        if ci.last() == cj.first() {
            ci.extend_from_slice(&cj[1..]);
        } else {
            ci.extend_from_slice(&cj);
        }
    }
    chains
}

fn chain_end_dir(pts: &[(usize, usize)], at_end: bool) -> [f32; 2] {
    let k = pts.len().min(5);
    let (a, b) = if at_end {
        (pts[pts.len() - k], pts[pts.len() - 1])
    } else {
        (pts[k - 1], pts[0])
    };
    let dx = b.0 as f32 - a.0 as f32;
    let dz = b.1 as f32 - a.1 as f32;
    let len = dx.hypot(dz);
    if len > 1e-6 {
        [dx / len, dz / len]
    } else {
        [1.0, 0.0]
    }
}

fn smooth_and_simplify(pts: &[[f32; 2]], closed: bool, eps: f32) -> Vec<[f32; 2]> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    // Two gentle Laplacian passes to remove pixel-staircase jitter while preserving endpoints.
    let mut cur = pts.to_vec();
    for _ in 0..2 {
        let prev = cur.clone();
        let n = prev.len();
        for i in 0..n {
            if !closed && (i == 0 || i + 1 == n) {
                continue;
            }
            let a = prev[(i + n - 1) % n];
            let b = prev[i];
            let c = prev[(i + 1) % n];
            cur[i] = [
                0.25 * a[0] + 0.5 * b[0] + 0.25 * c[0],
                0.25 * a[1] + 0.5 * b[1] + 0.25 * c[1],
            ];
        }
    }
    if closed { cur } else { rdp(&cur, eps) }
}

fn rdp(pts: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let a = pts[0];
    let b = *pts.last().unwrap();
    let mut max_d = -1.0f32;
    let mut idx = 0usize;
    for (i, &p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = point_seg_dist(p, a, b);
        if d > max_d {
            max_d = d;
            idx = i;
        }
    }
    if max_d > eps {
        let mut left = rdp(&pts[..=idx], eps);
        let right = rdp(&pts[idx..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![a, b]
    }
}

fn orient_closed_loop_hand_order(pts: &mut [[f32; 2]]) {
    if pts.len() < 3 {
        return;
    }
    let mut area = 0.0f32;
    let mut cx = 0.0f32;
    let mut cz = 0.0f32;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area += a[0] * b[1] - b[0] * a[1];
        cx += a[0];
        cz += a[1];
    }
    cx /= pts.len() as f32;
    cz /= pts.len() as f32;
    // Counter-clockwise orientation (positive signed area in X-right, Z-up).
    if area < 0.0 {
        pts.reverse();
    }
    // Start near ~75 degrees (top-right of the loop, as a hand begins writing 'o' or 'a').
    let target_angle = 75.0f32.to_radians();
    let start_i = pts
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let da = ((a[1] - cz).atan2(a[0] - cx) - target_angle).sin().abs()
                + (1.0 - ((a[1] - cz).atan2(a[0] - cx) - target_angle).cos());
            let db = ((b[1] - cz).atan2(b[0] - cx) - target_angle).sin().abs()
                + (1.0 - ((b[1] - cz).atan2(b[0] - cx) - target_angle).cos());
            da.total_cmp(&db)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    pts.rotate_left(start_i);
}

fn build_path_points(
    pts: &[[f32; 2]],
    radius_fn: impl Fn([f32; 2]) -> f32,
) -> (Vec<PathPoint>, f32) {
    let mut out = Vec::with_capacity(pts.len());
    let mut dist = 0.0f32;
    for (i, &p) in pts.iter().enumerate() {
        if i > 0 {
            dist += (p[0] - pts[i - 1][0]).hypot(p[1] - pts[i - 1][1]);
        }
        out.push(PathPoint {
            at: p,
            distance: dist,
            radius: radius_fn(p),
        });
    }
    (out, dist)
}

#[inline]
fn point_seg_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let abz = b[1] - a[1];
    let len_sq = abx * abx + abz * abz;
    if len_sq < 1e-12 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * abz) / len_sq).clamp(0.0, 1.0);
    (p[0] - (a[0] + abx * t)).hypot(p[1] - (a[1] + abz * t))
}
