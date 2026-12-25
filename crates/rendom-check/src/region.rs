use crate::{
    CheckFinding, CheckResult, Verdict, preview_final::box_downsample_rgb, stats::rgb_luma,
};
use rendom_image::Image;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Configuration for [`check_region_glitches`] and [`check_region_glitches_from_grids`].
///
/// Compares each frame `i` against both neighbours (`i-1` and `i+1`) on a block grid
/// (default `1/30` of the picture width). A single damaged frame stands out because a
/// connected 2D region differs sharply from both neighbours while those neighbours agree
/// with each other, and its score spikes above the surrounding frames' motion baseline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegionGlitchConfig {
    /// Number of square-proportioned blocks across the picture width (default `30`, i.e. 1/30 of width).
    pub blocks_across_width: u32,
    /// Minimum absolute RGB excess (in `[0.0, 1.0]`) for a block to be flagged (default `0.012`, ~3/255).
    pub block_abs_floor: f64,
    /// Minimum Weber-relative excess `excess / max(mid_level, 0.01)` for a block to be flagged (default `0.55`).
    pub block_rel_threshold: f64,
    /// Weight applied to neighbour disagreement `|P - N|` subtracted from `|C - 0.5*(P+N)|` (default `1.5`).
    pub neighbor_agree_weight: f64,
    /// Minimum number of 4-connected same-sign flagged blocks to form a candidate region (default `8`).
    pub min_region_blocks: usize,
    /// Minimum bounding-box width AND height in blocks to form a candidate 2D region (default `3`).
    pub min_region_side_blocks: u32,
    /// Small absolute score floor (sum of capped relative excesses in the region) to flag a glitch (default `5.0`).
    pub min_score_floor: f64,
    /// Rolling window half-width (in frames) used to adapt the limit to local clip motion (default `12`).
    pub rolling_window_radius: usize,
    /// Multiplier on the local 75th-percentile region score of surrounding frames (default `4.0`).
    pub local_p75_multiplier: f64,
    /// Multiplier on `max(score[i-1], score[i+1])` to enforce single-frame isolation against multi-frame motion (default `2.5`).
    pub immediate_neighbor_multiplier: f64,
}

impl Default for RegionGlitchConfig {
    fn default() -> Self {
        Self {
            blocks_across_width: 30,
            block_abs_floor: 0.012,
            block_rel_threshold: 0.55,
            neighbor_agree_weight: 1.5,
            min_region_blocks: 8,
            min_region_side_blocks: 3,
            min_score_floor: 5.0,
            rolling_window_radius: 12,
            local_p75_multiplier: 4.0,
            immediate_neighbor_multiplier: 2.5,
        }
    }
}

/// Location and size of a detected damaged region in both pixels and block-grid cells.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegionBox {
    /// Pixel X coordinate of the top-left corner.
    pub x: u32,
    /// Pixel Y coordinate of the top-left corner.
    pub y: u32,
    /// Pixel width of the bounding box.
    pub width: u32,
    /// Pixel height of the bounding box.
    pub height: u32,
    /// Block-grid X origin.
    pub block_x: u32,
    /// Block-grid Y origin.
    pub block_y: u32,
    /// Block-grid width.
    pub block_width: u32,
    /// Block-grid height.
    pub block_height: u32,
    /// Exact number of flagged blocks in the connected component.
    pub block_count: usize,
    /// Fraction of the whole picture covered by the flagged blocks (`0.0..=1.0`).
    pub area_fraction: f64,
}

/// One detected (or strike-suppressed) damaged-region outlier on a single frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegionGlitchRecord {
    pub frame_index: u32,
    pub tick: i64,
    pub region: RegionBox,
    pub score: f64,
    pub limit: f64,
    pub max_block_excess: f64,
    pub max_block_rel_excess: f64,
    pub suppressed_by_tick: Option<i64>,
}

/// Metrics returned by [`check_region_glitches`] and [`check_region_glitches_from_grids`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegionGlitchMetrics {
    pub frames_checked: usize,
    pub grid_cols: u32,
    pub grid_rows: u32,
    pub max_unallowed_score: f64,
    pub reported_glitches: Vec<RegionGlitchRecord>,
    pub suppressed_glitches: Vec<RegionGlitchRecord>,
}

/// Compact per-frame block-averaged RGB representation for memory-efficient long-clip checks.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockGridFrame {
    pub frame_index: u32,
    pub tick: i64,
    pub image_width: u32,
    pub image_height: u32,
    pub grid_cols: u32,
    pub grid_rows: u32,
    pub blocks: Vec<[f64; 3]>,
}

/// Reduces a colour [`Image`] to a compact `cols x rows` block grid (with `cols = blocks_across_width`
/// and square-proportioned rows) for use with [`check_region_glitches_from_grids`].
pub fn extract_block_grid(
    frame_index: u32,
    tick: i64,
    image: &Image,
    blocks_across_width: u32,
) -> Result<BlockGridFrame, String> {
    let cols = blocks_across_width.max(1);
    let rows = ((cols as f64) * (image.height() as f64) / (image.width() as f64))
        .round()
        .max(1.0) as u32;
    let rgb = image.to_srgb_rgb_f32().map_err(|e| e.to_string())?;
    let blocks = box_downsample_rgb(&rgb, image.width(), image.height(), cols, rows);
    Ok(BlockGridFrame {
        frame_index,
        tick,
        image_width: image.width(),
        image_height: image.height(),
        grid_cols: cols,
        grid_rows: rows,
        blocks,
    })
}

/// Checks an ordered sequence of `(frame_index, tick, &Image)` frames for single-frame
/// damaged regions (such as half-drawn frames or missing/corrupted tiles).
pub fn check_region_glitches(
    frames: &[(u32, i64, &Image)],
    allowed_event_ticks: &[i64],
    config: RegionGlitchConfig,
) -> Result<CheckResult<RegionGlitchMetrics>, String> {
    let mut grids = Vec::with_capacity(frames.len());
    let mut non_finite_findings = Vec::new();
    for &(frame_index, tick, image) in frames {
        let (nan_count, inf_count) = image.count_non_finite();
        if nan_count > 0 || inf_count > 0 {
            non_finite_findings.push(CheckFinding {
                check: "region_glitch".to_string(),
                code: "check.frame_nan_or_inf".to_string(),
                frame_index: Some(frame_index),
                tick: Some(tick),
                message: format!(
                    "frame {frame_index} (tick {tick}) contains non-finite values: {nan_count} NaN, {inf_count} Inf"
                ),
                next_step: "Inspect shader/raymarch math for NaN/Inf and re-render the frame.".to_string(),
                measured: Some((nan_count + inf_count) as f64),
                limit: Some(0.0),
            });
        }
        grids.push(extract_block_grid(
            frame_index,
            tick,
            image,
            config.blocks_across_width,
        )?);
    }
    let mut res = check_region_glitches_from_grids(&grids, allowed_event_ticks, config);
    if !non_finite_findings.is_empty() {
        for f in non_finite_findings {
            if !res
                .findings
                .iter()
                .any(|existing| existing.code == f.code && existing.frame_index == f.frame_index)
            {
                res.findings.push(f);
            }
        }
        res.verdict = Verdict::Fail;
    }
    Ok(res)
}

#[derive(Debug, Clone, Copy)]
struct CandidateRegion {
    score: f64,
    region: RegionBox,
    max_block_excess: f64,
    max_block_rel_excess: f64,
}

/// Checks pre-extracted [`BlockGridFrame`]s for single-frame damaged regions without holding
/// full-resolution images in memory.
pub fn check_region_glitches_from_grids(
    grids: &[BlockGridFrame],
    allowed_event_ticks: &[i64],
    config: RegionGlitchConfig,
) -> CheckResult<RegionGlitchMetrics> {
    let (grid_cols, grid_rows) = grids
        .first()
        .map(|g| (g.grid_cols, g.grid_rows))
        .unwrap_or((config.blocks_across_width.max(1), 1));

    if grids.is_empty() {
        return CheckResult {
            check: "region_glitch".to_string(),
            verdict: Verdict::Fail,
            metrics: RegionGlitchMetrics {
                frames_checked: 0,
                grid_cols,
                grid_rows,
                max_unallowed_score: 0.0,
                reported_glitches: Vec::new(),
                suppressed_glitches: Vec::new(),
            },
            findings: vec![CheckFinding {
                check: "region_glitch".to_string(),
                code: "check.empty_sequence".to_string(),
                frame_index: None,
                tick: None,
                message: "no frames supplied for region glitch check".to_string(),
                next_step: "Pass at least one frame to check_region_glitches.".to_string(),
                measured: Some(0.0),
                limit: Some(1.0),
            }],
        };
    }

    let mut non_finite_findings = Vec::new();
    for g in grids {
        let bad_blocks = g
            .blocks
            .iter()
            .filter(|b| !b[0].is_finite() || !b[1].is_finite() || !b[2].is_finite())
            .count();
        if bad_blocks > 0 {
            non_finite_findings.push(CheckFinding {
                check: "region_glitch".to_string(),
                code: "check.frame_nan_or_inf".to_string(),
                frame_index: Some(g.frame_index),
                tick: Some(g.tick),
                message: format!(
                    "frame {} (tick {}) has {bad_blocks} block(s) with non-finite values",
                    g.frame_index, g.tick
                ),
                next_step: "Inspect shader/raymarch math for NaN/Inf and re-render the frame."
                    .to_string(),
                measured: Some(bad_blocks as f64),
                limit: Some(0.0),
            });
        }
    }

    if grids.len() < 3 {
        let verdict = if non_finite_findings.is_empty() {
            Verdict::Pass
        } else {
            Verdict::Fail
        };
        return CheckResult {
            check: "region_glitch".to_string(),
            verdict,
            metrics: RegionGlitchMetrics {
                frames_checked: grids.len(),
                grid_cols,
                grid_rows,
                max_unallowed_score: 0.0,
                reported_glitches: Vec::new(),
                suppressed_glitches: Vec::new(),
            },
            findings: non_finite_findings,
        };
    }

    let n = grids.len();
    let mut candidates: Vec<Option<CandidateRegion>> = vec![None; n];
    let mut scores: Vec<f64> = vec![0.0; n];

    // Evaluate first frame (0) against its two right neighbours (1 and 2).
    if grids[0].grid_cols == grids[1].grid_cols
        && grids[0].grid_rows == grids[1].grid_rows
        && grids[0].grid_cols == grids[2].grid_cols
        && grids[0].grid_rows == grids[2].grid_rows
        && let Some(cand) = evaluate_edge(&grids[0], &grids[1], &grids[2], config)
    {
        scores[0] = cand.score;
        candidates[0] = Some(cand);
    }

    // Evaluate interior frames (1..n-1) against both immediate neighbours.
    for i in 1..(n - 1) {
        let p = &grids[i - 1];
        let c = &grids[i];
        let nxt = &grids[i + 1];
        if p.grid_cols != c.grid_cols
            || p.grid_rows != c.grid_rows
            || nxt.grid_cols != c.grid_cols
            || nxt.grid_rows != c.grid_rows
        {
            continue;
        }
        if let Some(cand) = evaluate_triplet(p, c, nxt, config) {
            scores[i] = cand.score;
            candidates[i] = Some(cand);
        }
    }

    // Evaluate last frame (n-1) against its two left neighbours (n-2 and n-3).
    if grids[n - 1].grid_cols == grids[n - 2].grid_cols
        && grids[n - 1].grid_rows == grids[n - 2].grid_rows
        && grids[n - 1].grid_cols == grids[n - 3].grid_cols
        && grids[n - 1].grid_rows == grids[n - 3].grid_rows
        && let Some(cand) = evaluate_edge(&grids[n - 1], &grids[n - 2], &grids[n - 3], config)
    {
        scores[n - 1] = cand.score;
        candidates[n - 1] = Some(cand);
    }

    // Determine which frames own an allowed strike/cut tick:
    // for frame i > 0, an event belongs strictly to the first frame at or after its tick (prev.tick < ev <= curr.tick).
    // for frame 0, a cut right after frame 0 (grids[0].tick < ev <= grids[1].tick) explains why frame 0 differs from frames 1 and 2.
    let matching_event = |i: usize| -> Option<i64> {
        if i == 0 {
            let t0 = grids[0].tick;
            let t1 = grids[1].tick;
            allowed_event_ticks
                .iter()
                .copied()
                .find(|&ev| t0 < ev && ev <= t1)
        } else {
            let prev_tick = grids[i - 1].tick;
            let curr_tick = grids[i].tick;
            allowed_event_ticks
                .iter()
                .copied()
                .find(|&ev| prev_tick < ev && ev <= curr_tick)
        }
    };

    let mut reported_glitches = Vec::new();
    let mut suppressed_glitches = Vec::new();
    let mut findings = non_finite_findings;
    let mut max_unallowed_score = 0.0f64;

    for i in 0..n {
        let Some(cand) = candidates[i] else {
            continue;
        };

        let lo = i.saturating_sub(config.rolling_window_radius);
        let hi = (i + config.rolling_window_radius + 1).min(n);
        let mut neigh_scores: Vec<f64> = Vec::with_capacity(hi.saturating_sub(lo));
        for j in lo..hi {
            if j == i {
                continue;
            }
            neigh_scores.push(scores[j]);
        }
        let p75 = percentile_75(&mut neigh_scores);
        let imm = if i == 0 {
            scores[1]
        } else if i == n - 1 {
            scores[n - 2]
        } else {
            scores[i - 1].max(scores[i + 1])
        };
        let limit = config
            .min_score_floor
            .max(p75 * config.local_p75_multiplier)
            .max(imm * config.immediate_neighbor_multiplier);

        let matched = matching_event(i);
        if matched.is_none() && cand.score > max_unallowed_score {
            max_unallowed_score = cand.score;
        }

        if cand.score > limit {
            let record = RegionGlitchRecord {
                frame_index: grids[i].frame_index,
                tick: grids[i].tick,
                region: cand.region,
                score: cand.score,
                limit,
                max_block_excess: cand.max_block_excess,
                max_block_rel_excess: cand.max_block_rel_excess,
                suppressed_by_tick: matched,
            };
            if matched.is_some() {
                suppressed_glitches.push(record);
            } else {
                let r = cand.region;
                findings.push(CheckFinding {
                    check: "region_glitch".to_string(),
                    code: "check.region_glitch".to_string(),
                    frame_index: Some(grids[i].frame_index),
                    tick: Some(grids[i].tick),
                    message: format!(
                        "damaged region on frame {} (tick {}) at x={} y={} size={}x{} px ({} blocks, {:.1}% of frame): score {:.2} > adaptive limit {:.2}",
                        grids[i].frame_index,
                        grids[i].tick,
                        r.x,
                        r.y,
                        r.width,
                        r.height,
                        r.block_count,
                        r.area_fraction * 100.0,
                        cand.score,
                        limit,
                    ),
                    next_step: "Inspect the highlighted region against its previous and next frames; re-render the frame if a tile or pass is missing.".to_string(),
                    measured: Some(cand.score),
                    limit: Some(limit),
                });
                reported_glitches.push(record);
            }
        }
    }

    let verdict = if findings.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    CheckResult {
        check: "region_glitch".to_string(),
        verdict,
        metrics: RegionGlitchMetrics {
            frames_checked: n,
            grid_cols,
            grid_rows,
            max_unallowed_score,
            reported_glitches,
            suppressed_glitches,
        },
        findings,
    }
}

fn evaluate_triplet(
    prev: &BlockGridFrame,
    curr: &BlockGridFrame,
    next: &BlockGridFrame,
    config: RegionGlitchConfig,
) -> Option<CandidateRegion> {
    let cols = curr.grid_cols as usize;
    let rows = curr.grid_rows as usize;
    let total = cols * rows;

    let mut excess = vec![0.0f64; total];
    let mut rel = vec![0.0f64; total];
    let mut sign = vec![0i8; total];
    let mut flagged = vec![false; total];

    for idx in 0..total {
        let p = prev.blocks[idx];
        let c = curr.blocks[idx];
        let n = next.blocks[idx];

        let mid = [
            0.5 * (p[0] + n[0]),
            0.5 * (p[1] + n[1]),
            0.5 * (p[2] + n[2]),
        ];
        let dev = (c[0] - mid[0])
            .abs()
            .max((c[1] - mid[1]).abs())
            .max((c[2] - mid[2]).abs());
        let agree = (p[0] - n[0])
            .abs()
            .max((p[1] - n[1]).abs())
            .max((p[2] - n[2]).abs());
        let dp = (c[0] - p[0])
            .abs()
            .max((c[1] - p[1]).abs())
            .max((c[2] - p[2]).abs());
        let dn = (c[0] - n[0])
            .abs()
            .max((c[1] - n[1]).abs())
            .max((c[2] - n[2]).abs());
        let both = dp.min(dn);

        let ex = (dev - config.neighbor_agree_weight * agree)
            .max(0.0)
            .min(both);
        let mid_level = mid[0].max(mid[1]).max(mid[2]).max(0.01);
        let rl = ex / mid_level;

        excess[idx] = ex;
        rel[idx] = rl;

        let dy = rgb_luma(c[0], c[1], c[2]) - rgb_luma(mid[0], mid[1], mid[2]);
        sign[idx] = if dy > 1e-6 {
            1
        } else if dy < -1e-6 {
            -1
        } else {
            0
        };

        flagged[idx] = ex >= config.block_abs_floor && rl >= config.block_rel_threshold;
    }

    find_best_region(curr, &excess, &rel, &sign, &flagged, config, |_| false)
}

/// Evaluates the first or last frame (`curr`) against its two consecutive same-side neighbours
/// (`near` at distance 1 and `far` at distance 2). Smooth constant-velocity motion has
/// `|curr - near| ≈ |near - far|` so `dn1 - neighbor_agree_weight * agree <= 0`, while a damaged
/// region on `curr` stands out sharply against both `near` and `far`.
///
/// A thing that moves more than its overlap stands alone in `curr` as well. Such a region is left
/// out if the same shift carries it to where `near` and `far` show that something moved away:
/// see [`motion_explains`].
fn evaluate_edge(
    curr: &BlockGridFrame,
    near: &BlockGridFrame,
    far: &BlockGridFrame,
    config: RegionGlitchConfig,
) -> Option<CandidateRegion> {
    let cols = curr.grid_cols as usize;
    let rows = curr.grid_rows as usize;
    let total = cols * rows;

    let mut excess = vec![0.0f64; total];
    let mut rel = vec![0.0f64; total];
    let mut sign = vec![0i8; total];
    let mut flagged = vec![false; total];

    for idx in 0..total {
        let c = curr.blocks[idx];
        let p = near.blocks[idx];
        let q = far.blocks[idx];

        let agree = (p[0] - q[0])
            .abs()
            .max((p[1] - q[1]).abs())
            .max((p[2] - q[2]).abs());
        let dn1 = (c[0] - p[0])
            .abs()
            .max((c[1] - p[1]).abs())
            .max((c[2] - p[2]).abs());
        let dn2 = (c[0] - q[0])
            .abs()
            .max((c[1] - q[1]).abs())
            .max((c[2] - q[2]).abs());
        let both = dn1.min(dn2);

        let ex = (dn1 - config.neighbor_agree_weight * agree)
            .max(0.0)
            .min(both);
        let ref_level = p[0].max(p[1]).max(p[2]).max(0.01);
        let rl = ex / ref_level;

        excess[idx] = ex;
        rel[idx] = rl;

        let dy = rgb_luma(c[0], c[1], c[2]) - rgb_luma(p[0], p[1], p[2]);
        sign[idx] = if dy > 1e-6 {
            1
        } else if dy < -1e-6 {
            -1
        } else {
            0
        };

        flagged[idx] = ex >= config.block_abs_floor && rl >= config.block_rel_threshold;
    }

    find_best_region(curr, &excess, &rel, &sign, &flagged, config, |region| {
        motion_explains(region, curr, near, far, config.block_abs_floor)
    })
}

/// Whether one shift explains a region of an end frame: `near` has the same colours there, and
/// between `near` and `far` just these blocks have changed. A hole or a missing tile fails the
/// first test if nothing near it looks like it, and the second if the picture stands still.
fn motion_explains(
    region: &[usize],
    curr: &BlockGridFrame,
    near: &BlockGridFrame,
    far: &BlockGridFrame,
    floor: f64,
) -> bool {
    /// Steps of the search in one block.
    const FINE: i32 = 4;
    /// The part of a region that must fit; its rim is mixed with what lies behind.
    const SHARE: f64 = 0.75;
    let apart = |a: [f64; 3], b: [f64; 3]| (0..3).fold(0.0f64, |m, c| m.max((a[c] - b[c]).abs()));
    let cols = curr.grid_cols as usize;
    // At most a quarter of the picture's width in one frame.
    let reach = (curr.grid_cols as i32 * FINE / 4).max(FINE);
    let fits = |dx: f64, dy: f64| {
        let (mut known, mut same, mut moved) = (0usize, 0usize, 0usize);
        for &idx in region {
            let (x, y) = ((idx % cols) as f64 + dx, (idx / cols) as f64 + dy);
            // What came in over the border of the picture can not be compared.
            let (Some(n), Some(f)) = (block_between(near, x, y), block_between(far, x, y)) else {
                continue;
            };
            let deviation = apart(curr.blocks[idx], near.blocks[idx]);
            known += 1;
            same += usize::from(apart(curr.blocks[idx], n) <= (0.25 * deviation).max(floor));
            moved += usize::from(apart(n, f) >= 0.5 * deviation);
        }
        let enough = SHARE * known as f64;
        2 * known >= region.len() && same as f64 >= enough && moved as f64 >= enough
    };
    (-reach..=reach).any(|dy| {
        (-reach..=reach).any(|dx| {
            fits(
                f64::from(dx) / f64::from(FINE),
                f64::from(dy) / f64::from(FINE),
            )
        })
    })
}

/// The colour at a place between blocks, or nothing outside the picture.
fn block_between(grid: &BlockGridFrame, x: f64, y: f64) -> Option<[f64; 3]> {
    let (cols, rows) = (grid.grid_cols as usize, grid.grid_rows as usize);
    if x < 0.0 || y < 0.0 || x > (cols - 1) as f64 || y > (rows - 1) as f64 {
        return None;
    }
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(cols - 1), (y0 + 1).min(rows - 1));
    let (u, v) = (x - x0 as f64, y - y0 as f64);
    let at = |x: usize, y: usize| grid.blocks[y * cols + x];
    let (a, b, c, d) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
    Some(std::array::from_fn(|i| {
        (a[i] * (1.0 - u) + b[i] * u) * (1.0 - v) + (c[i] * (1.0 - u) + d[i] * u) * v
    }))
}

fn find_best_region(
    curr: &BlockGridFrame,
    excess: &[f64],
    rel: &[f64],
    sign: &[i8],
    flagged: &[bool],
    config: RegionGlitchConfig,
    explained: impl Fn(&[usize]) -> bool,
) -> Option<CandidateRegion> {
    let cols = curr.grid_cols as usize;
    let rows = curr.grid_rows as usize;
    let total = cols * rows;

    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();
    let mut best: Option<CandidateRegion> = None;

    for y in 0..rows {
        for x in 0..cols {
            let start = y * cols + x;
            if !flagged[start] || visited[start] {
                continue;
            }
            let s0 = sign[start];
            visited[start] = true;
            queue.push_back((x, y));

            let mut members = Vec::new();
            let mut score = 0.0f64;
            let mut max_ex = 0.0f64;
            let mut max_rl = 0.0f64;
            let mut x0 = x;
            let mut x1 = x;
            let mut y0 = y;
            let mut y1 = y;

            while let Some((cx, cy)) = queue.pop_front() {
                let idx = cy * cols + cx;
                members.push(idx);
                let ex = excess[idx];
                let rl = rel[idx];
                score += rl.min(4.0);
                if ex > max_ex {
                    max_ex = ex;
                }
                if rl > max_rl {
                    max_rl = rl;
                }
                x0 = x0.min(cx);
                x1 = x1.max(cx);
                y0 = y0.min(cy);
                y1 = y1.max(cy);

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < cols && ny < rows {
                        let nidx = ny * cols + nx;
                        if flagged[nidx]
                            && !visited[nidx]
                            && (s0 == 0 || sign[nidx] == 0 || sign[nidx] == s0)
                        {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let bw = (x1 - x0 + 1) as u32;
            let bh = (y1 - y0 + 1) as u32;
            let count = members.len();
            if count >= config.min_region_blocks
                && bw >= config.min_region_side_blocks
                && bh >= config.min_region_side_blocks
                && best.is_none_or(|b| score > b.score)
                && !explained(&members)
            {
                let px_x0 =
                    ((x0 as f64) * (curr.image_width as f64) / (cols as f64)).floor() as u32;
                let px_x1 = (((x1 + 1) as f64) * (curr.image_width as f64) / (cols as f64))
                    .ceil()
                    .min(curr.image_width as f64) as u32;
                let px_y0 =
                    ((y0 as f64) * (curr.image_height as f64) / (rows as f64)).floor() as u32;
                let px_y1 = (((y1 + 1) as f64) * (curr.image_height as f64) / (rows as f64))
                    .ceil()
                    .min(curr.image_height as f64) as u32;

                let region = RegionBox {
                    x: px_x0,
                    y: px_y0,
                    width: px_x1.saturating_sub(px_x0),
                    height: px_y1.saturating_sub(px_y0),
                    block_x: x0 as u32,
                    block_y: y0 as u32,
                    block_width: bw,
                    block_height: bh,
                    block_count: count,
                    area_fraction: count as f64 / total.max(1) as f64,
                };

                best = Some(CandidateRegion {
                    score,
                    region,
                    max_block_excess: max_ex,
                    max_block_rel_excess: max_rl,
                });
            }
        }
    }

    best
}

fn percentile_75(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let pos = 0.75 * (values.len().saturating_sub(1)) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    values[lo] * (1.0 - frac) + values[hi] * frac
}
