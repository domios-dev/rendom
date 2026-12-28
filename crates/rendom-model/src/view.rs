use crate::{png, save};
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::path::Path;

pub(crate) const AXES: [(&str, Vec3, Vec3, Vec3); 6] = [
    ("front", [1., 0., 0.], [0., 0., -1.], [0., -1., 0.]),
    ("right", [0., 1., 0.], [0., 0., -1.], [1., 0., 0.]),
    ("back", [-1., 0., 0.], [0., 0., -1.], [0., 1., 0.]),
    ("left", [0., -1., 0.], [0., 0., -1.], [-1., 0., 0.]),
    ("top", [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]),
    ("bottom", [1., 0., 0.], [0., -1., 0.], [0., 0., -1.]),
];

#[derive(Clone, Copy)]
pub(crate) struct View {
    pub axes: [Vec3; 3],
    pub middle: Vec3,
    pub step: f32,
    pub size: u32,
}

impl View {
    pub fn new(mesh: &Mesh, axes: [Vec3; 3], size: u32) -> Self {
        Self::from_box(mesh.bounds, axes, size)
    }

    pub fn from_box(bounds: [Vec3; 2], axes: [Vec3; 3], size: u32) -> Self {
        let sz = [
            bounds[1][0] - bounds[0][0],
            bounds[1][1] - bounds[0][1],
            bounds[1][2] - bounds[0][2],
        ];
        let span = sz.into_iter().fold(0.0, f32::max).max(0.000001);
        let middle = [
            0.5 * (bounds[0][0] + bounds[1][0]),
            0.5 * (bounds[0][1] + bounds[1][1]),
            0.5 * (bounds[0][2] + bounds[1][2]),
        ];
        Self {
            axes,
            middle,
            step: 1.1 * span / size as f32,
            size,
        }
    }

    pub fn from_params(axes: [Vec3; 3], middle: Vec3, step: f32, size: u32) -> Self {
        Self {
            axes,
            middle,
            step,
            size,
        }
    }

    pub fn project(self, point: Vec3) -> Vec3 {
        let [x, y, z] = self.axes.map(|axis| dot(sub(point, self.middle), axis));
        [
            x / self.step + self.size as f32 / 2.0,
            y / self.step + self.size as f32 / 2.0,
            z,
        ]
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Sample {
    pub face: u32,
    pub bary: [f32; 3],
    pub depth: f32,
}

pub(crate) fn raster_triangle(size: u32, tri: [Vec3; 3], mut write: impl FnMut(usize, [f32; 3])) {
    let edge =
        |a: Vec3, b: Vec3, x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    let [a, b, c] = tri;
    let area = edge(a, b, c[0], c[1]);
    if area == 0.0 {
        return;
    }
    let ranges: [(u32, u32); 2] = std::array::from_fn(|i| {
        let low = a[i].min(b[i]).min(c[i]).floor() as u32;
        let high = (a[i].max(b[i]).max(c[i]).ceil() as u32).min(size);
        (low, high)
    });
    for y in ranges[1].0..ranges[1].1 {
        for x in ranges[0].0..ranges[0].1 {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let weights =
                [edge(b, c, px, py), edge(c, a, px, py), edge(a, b, px, py)].map(|w| w / area);
            if weights.iter().all(|&w| w >= -1.0e-6) {
                write((y * size + x) as usize, weights);
            }
        }
    }
}

pub(crate) fn raster_view(mesh: &Mesh, view: View) -> Vec<Sample> {
    let points: Vec<_> = mesh
        .corners
        .iter()
        .map(|corner| view.project(corner.place))
        .collect();
    let mut image = vec![
        Sample {
            face: u32::MAX,
            bary: [0.0; 3],
            depth: f32::NEG_INFINITY
        };
        (view.size * view.size) as usize
    ];
    for (face, triangle) in mesh.triangles.iter().enumerate() {
        let vertices = triangle.map(|index| points[index as usize]);
        raster_triangle(view.size, vertices, |at, bary| {
            let depth = dot(vertices.map(|v| v[2]), bary);
            if depth > image[at].depth {
                image[at] = Sample {
                    face: face as u32,
                    bary,
                    depth,
                };
            }
        });
    }
    image
}

#[derive(Debug, Serialize)]
pub struct RimView {
    pub view: String,
    pub mean_px: f32,
    pub p95_px: f32,
    pub raw_turn_deg_per_px: f32,
    pub thin_turn_deg_per_px: f32,
    pub zigzag_ratio: f32,
}

#[derive(Debug, Serialize)]
pub struct Silhouette {
    pub max_sampled_mm: f32,
    pub pixel_mm: f32,
    pub view_count: usize,
    pub silhouette_iou_min: f32,
    pub missing_pixels_pct: f32,
    pub exposed_backface_pct: f32,
    pub depth_p95_mm: f32,
    pub depth_recess_pct: f32,
    pub rim_mean_px: f32,
    pub rim_p95_px: f32,
    pub rim_raw_turn_deg_per_px: f32,
    pub rim_thin_turn_deg_per_px: f32,
    pub rim_zigzag_ratio: f32,
    pub rim_views_px: Vec<RimView>,
    pub worst_view: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_place_m: Option<[f32; 3]>,
}

const PREVIEW_SIZE: u32 = 384;

fn triangle_unit_normals(mesh: &Mesh) -> Vec<Vec3> {
    mesh.triangles
        .iter()
        .map(|tri| {
            let [a, b, c] = tri.map(|i| mesh.corners[i as usize].place);
            let n = cross(sub(b, a), sub(c, a));
            let len = dot(n, n).sqrt();
            if len > 1e-12 {
                n.map(|v| v / len)
            } else {
                [0.0; 3]
            }
        })
        .collect()
}

fn sample_world_point(mesh: &Mesh, sample: Sample) -> Vec3 {
    let tri = mesh.triangles[sample.face as usize];
    let p = tri.map(|i| mesh.corners[i as usize].place);
    add(
        add(scale(p[0], sample.bary[0]), scale(p[1], sample.bary[1])),
        scale(p[2], sample.bary[2]),
    )
}

pub fn compare(heavy: &Mesh, light: &Mesh, preview: Option<&Path>) -> Result<Silhouette, Error> {
    let mut max_pixels = 0.0_f32;
    let mut pixel_mm = 0.0_f32;
    let heavy_normals = triangle_unit_normals(heavy);
    let light_normals = triangle_unit_normals(light);
    let sz = [
        heavy.bounds[1][0] - heavy.bounds[0][0],
        heavy.bounds[1][1] - heavy.bounds[0][1],
        heavy.bounds[1][2] - heavy.bounds[0][2],
    ];
    let span = sz.into_iter().fold(0.0_f32, f32::max).max(1e-4);

    let mut iou_min = 1.0_f32;
    let mut missing_pct_max = 0.0_f32;
    let mut backface_pct_max = 0.0_f32;
    let mut recess_pct_max = 0.0_f32;
    let mut all_depth_diffs_mm: Vec<f32> = Vec::new();
    let mut worst_score = 0.0_f32;
    let mut worst_view = String::from("front");
    let mut worst_place_m: Option<[f32; 3]> = None;

    for (name, across, down, toward) in AXES {
        let view = View::new(heavy, [across, down, toward], PREVIEW_SIZE);
        pixel_mm = view.step * 1000.0;
        let recess_thresh_m = (0.03 * span).max(3.0 * view.step);
        let a = raster_view(heavy, view);
        let b = raster_view(light, view);
        let outlines = [outline(&a), outline(&b)];
        for (i, own) in outlines.iter().enumerate() {
            let target = &outlines[1 - i];
            let distance = outline_distance(target);
            max_pixels = max_pixels.max(
                own.iter()
                    .zip(distance)
                    .filter(|(at, _)| **at)
                    .map(|(_, distance)| distance)
                    .fold(0.0, f32::max),
            );
        }

        let mut heavy_cov = 0usize;
        let mut light_cov = 0usize;
        let mut inter = 0usize;
        let mut union = 0usize;
        let mut missing = 0usize;
        let mut exposed_bf = 0usize;
        let mut recessed = 0usize;
        let mut view_worst_err = 0.0_f32;
        let mut view_worst_pt: Option<[f32; 3]> = None;

        for (sa, sb) in a.iter().zip(&b) {
            let ha = sa.face != u32::MAX;
            let hb = sb.face != u32::MAX;
            if ha {
                heavy_cov += 1;
            }
            if hb {
                light_cov += 1;
            }
            if ha || hb {
                union += 1;
            }
            if ha && hb {
                inter += 1;
                let hn = heavy_normals[sa.face as usize];
                let ln = light_normals[sb.face as usize];
                let heavy_front = dot(hn, toward) > 0.05;
                let light_back = dot(ln, toward) < -0.05;
                if heavy_front && light_back {
                    exposed_bf += 1;
                    let score = 2.0 * span;
                    if score > view_worst_err {
                        view_worst_err = score;
                        view_worst_pt = Some(sample_world_point(light, *sb));
                    }
                }
                let dz = sa.depth - sb.depth;
                all_depth_diffs_mm.push(dz.abs() * 1000.0);
                if dz > recess_thresh_m {
                    recessed += 1;
                    if dz > view_worst_err {
                        view_worst_err = dz;
                        view_worst_pt = Some(sample_world_point(heavy, *sa));
                    }
                }
            } else if ha && !hb {
                missing += 1;
                let score = 1.5 * span;
                if score > view_worst_err {
                    view_worst_err = score;
                    view_worst_pt = Some(sample_world_point(heavy, *sa));
                }
            }
        }
        if union > 0 {
            iou_min = iou_min.min(inter as f32 / union as f32);
        }
        let miss_pct = if heavy_cov > 0 {
            100.0 * missing as f32 / heavy_cov as f32
        } else {
            0.0
        };
        let bf_pct = if light_cov > 0 {
            100.0 * exposed_bf as f32 / light_cov as f32
        } else {
            0.0
        };
        let rec_pct = if inter > 0 {
            100.0 * recessed as f32 / inter as f32
        } else {
            0.0
        };
        missing_pct_max = missing_pct_max.max(miss_pct);
        backface_pct_max = backface_pct_max.max(bf_pct);
        recess_pct_max = recess_pct_max.max(rec_pct);
        let view_severity = bf_pct * 4.0 + miss_pct * 2.0 + rec_pct * 2.0;
        if view_severity > worst_score {
            worst_score = view_severity;
            worst_view = name.to_string();
            worst_place_m = view_worst_pt;
        }

        if name == "front"
            && let Some(path) = preview
        {
            let view = View::new(
                heavy,
                [
                    [0.8660254, 0.5, 0.0],
                    [0.12940952, -0.22414386, -0.9659258],
                    [0.4829629, -0.8365163, 0.25881904],
                ],
                PREVIEW_SIZE,
            );
            wire_pair(path, view, [heavy, light])?;
        }
    }
    let depth_p95_mm = if all_depth_diffs_mm.is_empty() {
        0.0
    } else {
        all_depth_diffs_mm.sort_by(|a, b| a.total_cmp(b));
        let idx = ((all_depth_diffs_mm.len() as f32 * 0.95) as usize)
            .min(all_depth_diffs_mm.len() - 1);
        all_depth_diffs_mm[idx]
    };
    let (rim_mean_px, rim_p95_px, rim_raw_turn_deg_per_px, rim_thin_turn_deg_per_px, rim_zigzag_ratio, rim_views_px) =
        measure_rim_deviation(heavy, light, span);
    Ok(Silhouette {
        max_sampled_mm: max_pixels * pixel_mm,
        pixel_mm,
        view_count: AXES.len(),
        silhouette_iou_min: iou_min,
        missing_pixels_pct: missing_pct_max,
        exposed_backface_pct: backface_pct_max,
        depth_p95_mm,
        depth_recess_pct: recess_pct_max,
        rim_mean_px,
        rim_p95_px,
        rim_raw_turn_deg_per_px,
        rim_thin_turn_deg_per_px,
        rim_zigzag_ratio,
        rim_views_px,
        worst_view,
        worst_place_m,
    })
}

/// Extract outer silhouette and internal overhang rim pixels (foreground pixels
/// adjacent to background or to a depth drop > `drop_m`).
fn overhang_rim(samples: &[Sample], size: usize, drop_m: f32) -> Vec<bool> {
    samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if s.face == u32::MAX {
                return false;
            }
            let x = i % size;
            let y = i / size;
            if x == 0 || y == 0 || x + 1 == size || y + 1 == size {
                return true;
            }
            [i - 1, i + 1, i - size, i + size].iter().any(|&j| {
                let nb = samples[j];
                nb.face == u32::MAX || (s.depth - nb.depth) > drop_m
            })
        })
        .collect()
}

fn chamfer_distance_grid(mask: &[bool], size: usize) -> Vec<f32> {
    let mut d: Vec<f32> = mask
        .iter()
        .map(|&m| if m { 0.0 } else { (2 * size) as f32 })
        .collect();
    let diag = std::f32::consts::SQRT_2;
    for i in 0..d.len() {
        let x = i % size;
        if x > 0 {
            d[i] = d[i].min(d[i - 1] + 1.0);
        }
        if i >= size {
            d[i] = d[i].min(d[i - size] + 1.0);
            if x > 0 {
                d[i] = d[i].min(d[i - size - 1] + diag);
            }
            if x + 1 < size {
                d[i] = d[i].min(d[i - size + 1] + diag);
            }
        }
    }
    for i in (0..d.len()).rev() {
        let x = i % size;
        if x + 1 < size {
            d[i] = d[i].min(d[i + 1] + 1.0);
        }
        if i + size < d.len() {
            d[i] = d[i].min(d[i + size] + 1.0);
            if x > 0 {
                d[i] = d[i].min(d[i + size - 1] + diag);
            }
            if x + 1 < size {
                d[i] = d[i].min(d[i + size + 1] + diag);
            }
        }
    }
    d
}

/// Trace ordered 8-connected pixel chains along a binary rim mask and measure
/// roughness ALONG the rim: total unsigned turning angle (degrees) per unit pixel
/// arc length at stride 3 after 1-pass [0.25, 0.5, 0.25] Bresenham de-stairing.
/// Single-triangle saw teeth (3-8 px zigzags) produce markedly higher turning per
/// length than smooth curved raw rims.
fn rim_turning_deg_per_px(mask: &[bool], size: usize) -> (f64, f64) {
    const DIRS: [(isize, isize); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let deg_of = |x: usize, y: usize| -> usize {
        let mut d = 0usize;
        for (dx, dy) in DIRS {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx >= 0
                && ny >= 0
                && (nx as usize) < size
                && (ny as usize) < size
                && mask[ny as usize * size + nx as usize]
            {
                d += 1;
            }
        }
        d
    };
    let mut visited = vec![false; size * size];
    // Start from endpoints (degree == 1) first, then trace remaining cycles.
    let mut seeds = Vec::new();
    for pass in 0..2 {
        for y in 0..size {
            for x in 0..size {
                let i = y * size + x;
                if mask[i] && (pass == 1 || deg_of(x, y) == 1) {
                    seeds.push((x, y));
                }
            }
        }
    }

    let mut total_turn_deg = 0.0_f64;
    let mut total_arc_px = 0.0_f64;
    for (sx, sy) in seeds {
        let si = sy * size + sx;
        if visited[si] {
            continue;
        }
        let mut chain: Vec<[f32; 2]> = Vec::new();
        let mut cx = sx;
        let mut cy = sy;
        let mut prev_dir: Option<[f32; 2]> = None;
        loop {
            visited[cy * size + cx] = true;
            chain.push([cx as f32, cy as f32]);
            let mut best: Option<(usize, usize, f32)> = None;
            for (di, &(dx, dy)) in DIRS.iter().enumerate() {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx < 0 || ny < 0 || (nx as usize) >= size || (ny as usize) >= size {
                    continue;
                }
                let ni = ny as usize * size + nx as usize;
                if !mask[ni] || visited[ni] {
                    continue;
                }
                let len = ((dx * dx + dy * dy) as f32).sqrt();
                let dir = [dx as f32 / len, dy as f32 / len];
                let straight = prev_dir.map_or(0.0, |p| p[0] * dir[0] + p[1] * dir[1]);
                // Slightly prefer 4-connected steps to avoid jumping diagonally across 1px corners.
                let score = straight + if di < 4 { 0.15 } else { 0.0 };
                if best.is_none_or(|(_, _, bs)| score > bs) {
                    best = Some((nx as usize, ny as usize, score));
                }
            }
            let Some((nx, ny, _)) = best else {
                break;
            };
            let dx = nx as f32 - cx as f32;
            let dy = ny as f32 - cy as f32;
            let len = dx.hypot(dy).max(1e-6);
            prev_dir = Some([dx / len, dy / len]);
            cx = nx;
            cy = ny;
        }
        if chain.len() < 28 {
            continue;
        }
        // Two-pass binomial [1,4,6,4,1]/16 smoothing along the pixel chain annihilates
        // 2-px Bresenham grid stair-stepping (cos^4(pi/2) = 0) while preserving >75% of
        // real 6-14 px single-triangle saw-tooth zigzags at 768x768.
        let mut smooth = chain;
        for _ in 0..2 {
            let prev = smooth.clone();
            for i in 1..prev.len() - 1 {
                smooth[i] = [
                    0.25 * prev[i - 1][0] + 0.5 * prev[i][0] + 0.25 * prev[i + 1][0],
                    0.25 * prev[i - 1][1] + 0.5 * prev[i][1] + 0.25 * prev[i + 1][1],
                ];
            }
        }
        // Measure signed-curvature oscillation (high-frequency zigzag |k[i+s] - k[i]| per px):
        // smooth spirals, berries, and leaf arcs turn monotonically so |k[i+s] - k[i]| ~ 0,
        // while single-triangle saw teeth swing left-right-left and score sharply higher!
        let stride = 3usize;
        if smooth.len() < 3 * stride + 2 {
            continue;
        }
        let mut signed_k = Vec::with_capacity(smooth.len());
        let mut step_len = Vec::with_capacity(smooth.len());
        for i in stride..smooth.len() - stride {
            let v1 = [
                smooth[i][0] - smooth[i - stride][0],
                smooth[i][1] - smooth[i - stride][1],
            ];
            let v2 = [
                smooth[i + stride][0] - smooth[i][0],
                smooth[i + stride][1] - smooth[i][1],
            ];
            let l1 = v1[0].hypot(v1[1]);
            let l2 = v2[0].hypot(v2[1]);
            if l1 < 0.5 || l2 < 0.5 {
                signed_k.push(0.0_f64);
                step_len.push(0.0_f64);
            } else {
                let cross2 = v1[0] * v2[1] - v1[1] * v2[0];
                let dot2 = v1[0] * v2[0] + v1[1] * v2[1];
                signed_k.push(f64::from(cross2.atan2(dot2).to_degrees()));
                step_len.push(0.5 * f64::from(l1 + l2));
            }
        }
        for i in 0..signed_k.len().saturating_sub(stride) {
            let arc = 0.5 * (step_len[i] + step_len[i + stride]);
            if arc > 0.5 {
                total_turn_deg += (signed_k[i + stride] - signed_k[i]).abs();
                total_arc_px += arc;
            }
        }
    }
    (total_turn_deg, total_arc_px)
}

/// Measure bidirectional overhang & silhouette rim-line deviation AND roughness along
/// the rim (zigzag: turning angle per pixel length, raw against thin) across three
/// views (front, right, three-quarter front-left) at 512x512.
fn measure_rim_deviation(
    heavy: &Mesh,
    light: &Mesh,
    span: f32,
) -> (f32, f32, f32, f32, f32, Vec<RimView>) {
    const RIM_SIZE: u32 = 768;
    let views: [(&str, [Vec3; 3]); 3] = [
        ("front", [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]]),
        ("right", [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]),
        (
            "three_quarter",
            [
                [0.70710677, -0.70710677, 0.0],
                [0.0, 0.0, -1.0],
                [-0.70710677, -0.70710677, 0.0],
            ],
        ),
    ];
    let drop_m = 0.030 * span;
    let sz = RIM_SIZE as usize;
    let mut all_dists: Vec<f32> = Vec::new();
    let mut all_raw_turn = 0.0_f64;
    let mut all_raw_arc = 0.0_f64;
    let mut all_thin_turn = 0.0_f64;
    let mut all_thin_arc = 0.0_f64;
    let mut per_view = Vec::with_capacity(3);
    for (name, axes) in views {
        let v = View::new(heavy, axes, RIM_SIZE);
        let a = raster_view(heavy, v);
        let b = raster_view(light, v);
        let ra = overhang_rim(&a, sz, drop_m);
        let rb = overhang_rim(&b, sz, drop_m);
        let (rt, rarc) = rim_turning_deg_per_px(&ra, sz);
        let (tt, tarc) = rim_turning_deg_per_px(&rb, sz);
        all_raw_turn += rt;
        all_raw_arc += rarc;
        all_thin_turn += tt;
        all_thin_arc += tarc;
        let raw_tpp = if rarc > 1.0 { (rt / rarc) as f32 } else { 0.0 };
        let thin_tpp = if tarc > 1.0 { (tt / tarc) as f32 } else { 0.0 };
        let zz_ratio = if raw_tpp > 1e-4 {
            thin_tpp / raw_tpp
        } else {
            1.0
        };

        let da = chamfer_distance_grid(&ra, sz);
        let db = chamfer_distance_grid(&rb, sz);
        let mut vd: Vec<f32> = Vec::new();
        for i in 0..sz * sz {
            if ra[i] {
                vd.push(db[i]);
            }
            if rb[i] {
                vd.push(da[i]);
            }
        }
        if vd.is_empty() {
            per_view.push(RimView {
                view: name.to_string(),
                mean_px: 0.0,
                p95_px: 0.0,
                raw_turn_deg_per_px: raw_tpp,
                thin_turn_deg_per_px: thin_tpp,
                zigzag_ratio: zz_ratio,
            });
            continue;
        }
        let mean = vd.iter().sum::<f32>() / vd.len() as f32;
        vd.sort_by(|x, y| x.total_cmp(y));
        let p95 = vd[((vd.len() as f32 * 0.95) as usize).min(vd.len() - 1)];
        all_dists.extend_from_slice(&vd);
        per_view.push(RimView {
            view: name.to_string(),
            mean_px: mean,
            p95_px: p95,
            raw_turn_deg_per_px: raw_tpp,
            thin_turn_deg_per_px: thin_tpp,
            zigzag_ratio: zz_ratio,
        });
    }
    let raw_all = if all_raw_arc > 1.0 {
        (all_raw_turn / all_raw_arc) as f32
    } else {
        0.0
    };
    let thin_all = if all_thin_arc > 1.0 {
        (all_thin_turn / all_thin_arc) as f32
    } else {
        0.0
    };
    let zz_all = if raw_all > 1e-4 {
        thin_all / raw_all
    } else {
        1.0
    };
    if all_dists.is_empty() {
        return (0.0, 0.0, raw_all, thin_all, zz_all, per_view);
    }
    let mean_all = all_dists.iter().sum::<f32>() / all_dists.len() as f32;
    all_dists.sort_by(|x, y| x.total_cmp(y));
    let p95_all = all_dists[((all_dists.len() as f32 * 0.95) as usize).min(all_dists.len() - 1)];
    (mean_all, p95_all, raw_all, thin_all, zz_all, per_view)
}

fn outline(samples: &[Sample]) -> Vec<bool> {
    let size = PREVIEW_SIZE as usize;
    samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            s.face != u32::MAX
                && (i < size
                    || i + size >= samples.len()
                    || i % size == 0
                    || i % size == size - 1
                    || [i - 1, i + 1, i - size, i + size]
                        .iter()
                        .any(|&j| samples[j].face == u32::MAX))
        })
        .collect()
}

// Eight-neighbour chamfer distance between sampled outline pixels.
fn outline_distance(mask: &[bool]) -> Vec<f32> {
    let size = PREVIEW_SIZE as usize;
    let mut d: Vec<_> = mask
        .iter()
        .map(|&m| if m { 0.0 } else { (2 * size) as f32 })
        .collect();
    let diagonal = std::f32::consts::SQRT_2;
    for i in 0..d.len() {
        let x = i % size;
        if x > 0 {
            d[i] = d[i].min(d[i - 1] + 1.0);
        }
        if i >= size {
            d[i] = d[i].min(d[i - size] + 1.0);
            if x > 0 {
                d[i] = d[i].min(d[i - size - 1] + diagonal);
            }
            if x + 1 < size {
                d[i] = d[i].min(d[i - size + 1] + diagonal);
            }
        }
    }
    for i in (0..d.len()).rev() {
        let x = i % size;
        if x + 1 < size {
            d[i] = d[i].min(d[i + 1] + 1.0);
        }
        if i + size < d.len() {
            d[i] = d[i].min(d[i + size] + 1.0);
            if x > 0 {
                d[i] = d[i].min(d[i + size - 1] + diagonal);
            }
            if x + 1 < size {
                d[i] = d[i].min(d[i + size + 1] + diagonal);
            }
        }
    }
    d
}

fn wire_pair(path: &Path, view: View, models: [&Mesh; 2]) -> Result<(), Error> {
    let images = models.map(|model| raster_view(model, view));
    let stride = view.size as usize;
    let mut pixels = Vec::with_capacity(stride * stride * 8);
    for y in 0..stride {
        for (mesh, image) in models.iter().zip(&images) {
            for x in 0..stride {
                let sample = image[y * stride + x];
                let colour = if sample.face == u32::MAX {
                    [28, 32, 38, 255]
                } else {
                    let corners =
                        mesh.triangles[sample.face as usize].map(|i| mesh.corners[i as usize]);
                    let projected = corners.map(|corner| view.project(corner.place));
                    let [a, b, c] = projected;
                    let twice_area =
                        ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
                    let distance = (0..3)
                        .map(|i| {
                            let edge = sub(projected[(i + 1) % 3], projected[(i + 2) % 3]);
                            sample.bary[i] * twice_area / edge[0].hypot(edge[1]).max(1.0e-8)
                        })
                        .fold(f32::INFINITY, f32::min);
                    let normal =
                        std::array::from_fn(|i| dot(corners.map(|c| c.normal[i]), sample.bary));
                    let value = (155.0 + 65.0 * dot(normal, [0.35, -0.48, 0.8])) as u8;
                    let line = (distance / 0.9).clamp(0.0, 1.0);
                    let tone = (43.0 + (f32::from(value) - 43.0) * line) as u8;
                    [tone, tone.saturating_add(9), tone.saturating_add(15), 255]
                };
                pixels.extend_from_slice(&colour);
            }
        }
    }
    save(path, &png([view.size * 2, view.size], &pixels)?)
}
