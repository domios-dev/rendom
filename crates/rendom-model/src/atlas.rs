use crate::check;
use crate::view::raster_triangle;
use crate::{png, refused, save};
use rendom_core::Error;
use rendom_core::math::{Vec3, cross, dot, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::ffi::c_void;
use std::path::Path;

unsafe extern "C" {
    fn model_atlas(
        places: *const f32,
        normals: *const f32,
        vertices: u32,
        indices: *const u32,
        count: u32,
        materials: *const u32,
        size: u32,
        padding: u32,
        normal_dev: f32,
        normal_seam: f32,
        max_cost: f32,
        roundness: f32,
        straightness: f32,
        max_chart_area: f32,
        info: *mut u32,
    ) -> *mut c_void;
    fn model_atlas_repack_uvs(
        uvs: *const f32,
        vertices: u32,
        indices: *const u32,
        count: u32,
        chart_ids: *const u32,
        size: u32,
        padding: u32,
        info: *mut u32,
    ) -> *mut c_void;
    fn model_atlas_copy(
        atlas: *mut c_void,
        indices: *mut u32,
        source: *mut u32,
        uv: *mut f32,
        chart: *mut i32,
    );
}

#[derive(Clone, Copy, Debug)]
pub struct FocusBox {
    pub bounds_m: [Vec3; 2],
    /// Linear texel-density multiplier (e.g. 2.0 gives ~4x texel area in the atlas).
    pub weight: f32,
}

#[derive(Clone, Debug, Default)]
pub struct UnwrapWeights {
    pub focus: Vec<FocusBox>,
    /// Give downward-facing surfaces (underside/belly, n.z < -0.45) fewer texels
    /// so visible upper/front/focus areas get higher map resolution.
    pub downweight_underside: bool,
}

#[derive(Debug, Serialize)]
pub struct Atlas {
    pub charts: u32,
    pub size: u32,
    pub texels_per_metre: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub focus_texels_per_metre: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rest_texels_per_metre: Option<f64>,
    pub padding_texels: f32,
}

pub fn unwrap(
    input: &Mesh,
    size: u32,
    padding: u32,
    layout: &Path,
) -> Result<(Mesh, Atlas), Error> {
    unwrap_weighted(input, size, padding, layout, &UnwrapWeights::default())
}

pub fn unwrap_weighted(
    input: &Mesh,
    size: u32,
    padding: u32,
    layout: &Path,
    weights: &UnwrapWeights,
) -> Result<(Mesh, Atlas), Error> {
    unwrap_core(input, size, padding, Some(layout), weights, false)
}

/// Generates a unique non-overlapping UV atlas in memory without writing a layout image to disk.
/// Accepts multi-component architectural meshes without enforcing single-body chart caps.
pub fn unwrap_in_memory(
    input: &Mesh,
    size: u32,
    padding: u32,
    weights: &UnwrapWeights,
) -> Result<(Mesh, Atlas), Error> {
    unwrap_core(input, size, padding, None, weights, true)
}

fn unwrap_core(
    input: &Mesh,
    size: u32,
    padding: u32,
    layout: Option<&Path>,
    weights: &UnwrapWeights,
    allow_many_charts: bool,
) -> Result<(Mesh, Atlas), Error> {
    atlas_size(size)?;
    if padding == 0 || padding > size / 16 {
        return Err(refused(
            "padding must be between 1 and one sixteenth of the atlas edge",
            "set --padding in pixels",
        ));
    }
    if !input.pictures.is_empty() {
        return Err(refused(
            "unwrap would replace the texture coordinates of an already painted model",
            "keep it as the heavy source and unwrap an unpainted light surface",
        ));
    }
    // xatlas applies absolute geometric tolerances internally. Keep its working
    // coordinates independent of the model's dimensions in metres.
    let middle = input.middle();
    let span = input.size().into_iter().fold(0.0, f32::max).max(1.0e-12);
    let places: Vec<_> = input
        .corners
        .iter()
        .map(|c| std::array::from_fn::<_, 3, _>(|i| (c.place[i] - middle[i]) * (1000.0 / span)))
        .collect();
    let normals: Vec<_> = input.corners.iter().map(|c| c.normal).collect();
    let has_weights = !weights.focus.is_empty() || weights.downweight_underside;
    let mut materials = vec![0u32; input.triangles.len()];
    for part in &input.parts {
        let start = part.first as usize;
        materials[start..start + part.count as usize].fill(part.material);
    }
    let mut face_scale = vec![1.0_f32; input.triangles.len()];
    let mut face_in_focus = vec![false; input.triangles.len()];
    if has_weights {
        for (fi, tri) in input.triangles.iter().enumerate() {
            let [a, b, c] = tri.map(|i| input.corners[i as usize].place);
            let ctr = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            let mut bucket = 0u32;
            let mut scale_f = 1.0_f32;
            for (bi, fb) in weights.focus.iter().enumerate() {
                if (0..3).all(|k| ctr[k] >= fb.bounds_m[0][k] && ctr[k] <= fb.bounds_m[1][k]) {
                    let w = fb.weight.clamp(0.5, 4.0);
                    if w > scale_f || !face_in_focus[fi] {
                        scale_f = w;
                        bucket = (bi + 1) as u32;
                    }
                    face_in_focus[fi] = true;
                }
            }
            if !face_in_focus[fi] && weights.downweight_underside {
                let fnrm = cross(sub(b, a), sub(c, a));
                let l = dot(fnrm, fnrm).sqrt();
                if l > 1e-12 && fnrm[2] / l < -0.45 {
                    scale_f = 0.60;
                    bucket = 1000;
                }
            }
            face_scale[fi] = scale_f;
            materials[fi] = materials[fi] * 2048 + bucket;
        }
    }
    let vertices =
        u32::try_from(places.len()).map_err(|_| atlas_error("too many vertices or indices"))?;
    let count = u32::try_from(input.triangles.as_flattened().len())
        .map_err(|_| atlas_error("too many vertices or indices"))?;
    let max_charts = if allow_many_charts {
        usize::MAX
    } else {
        let input_topo = check::shape(input);
        let genus = ((2 - input_topo.euler_characteristic).max(0) / 2) as usize;
        ((input.triangles.len() / 50).max(64) + genus * 9)
            .min((input.triangles.len() / 8).max(64))
    };

    // Try smooth angle-merged settings first; if folded overhangs cause UV overlaps,
    // surgically detach only the overlapping triangles (via temporary xatlas face IDs)
    // so the rest of the mesh keeps its large, clean, angle-merged charts.
    let run_once = |chart_places: &[[f32; 3]],
                    chart_normals: &[[f32; 3]],
                    normal_dev: f32,
                    normal_seam: f32,
                    max_cost: f32,
                    roundness: f32,
                    straightness: f32,
                    max_chart_area: f32,
                    face_mats: &[u32]|
     -> Result<(Mesh, u32, Vec<i32>, f32, check::Check), Error> {
        let mut info = [0; 4];
        let atlas = unsafe {
            model_atlas(
                chart_places.as_flattened().as_ptr(),
                chart_normals.as_flattened().as_ptr(),
                vertices,
                input.triangles.as_flattened().as_ptr(),
                count,
                face_mats.as_ptr(),
                size,
                padding,
                normal_dev,
                normal_seam,
                max_cost,
                roundness,
                straightness,
                max_chart_area,
                info.as_mut_ptr(),
            )
        };
        if atlas.is_null() {
            return Err(atlas_error("packing did not return one atlas"));
        }
        let [width, height, verts_out, charts] = info;
        let mut triangles = vec![[0u32; 3]; input.triangles.len()];
        let mut source = vec![0; verts_out as usize];
        let mut uv = vec![[0.0; 2]; verts_out as usize];
        let mut chart = vec![-1; verts_out as usize];
        unsafe {
            model_atlas_copy(
                atlas,
                triangles.as_flattened_mut().as_mut_ptr(),
                source.as_mut_ptr(),
                uv.as_flattened_mut().as_mut_ptr(),
                chart.as_mut_ptr(),
            )
        };
        if chart.iter().any(|&i| i < 0)
            || source.iter().any(|&i| i as usize >= input.corners.len())
            || triangles.iter().flatten().any(|&i| i >= verts_out)
        {
            return Err(atlas_error("xatlas skipped invalid faces"));
        }
        if triangles
            .iter()
            .zip(&input.triangles)
            .any(|(new, old)| new.map(|i| source[i as usize]) != *old)
        {
            return Err(atlas_error(
                "xatlas did not preserve the input triangle corners",
            ));
        }
        let extent = width.max(height) as f32 + 2.0 * padding as f32;
        let mut mesh = input.clone();
        mesh.triangles = triangles;
        mesh.corners = source
            .iter()
            .zip(&uv)
            .map(|(&i, &uv)| {
                let mut c = input.corners[i as usize];
                c.uv = uv.map(|v| (v + padding as f32) / extent);
                c
            })
            .collect();
        if !input.patterns.is_empty() {
            mesh.patterns = source.iter().map(|&i| input.patterns[i as usize]).collect();
        }
        let audit = check(&mesh, size);
        Ok((mesh, charts, chart, extent, audit))
    };

    let (mut mesh, mut charts, mut chart, mut extent, mut audit) =
        run_once(&places, &normals, 2.0, 4.0, 2.5, 0.08, 2.0, 0.0, &materials)?;
    let is_good = |a: &check::Check| {
        a.uv_faces == a.triangles
            && a.uv_overlap_pairs == 0
            && a.uv_outside_faces == 0
            && a.uv_charts <= max_charts
    };
    let mut best_params = (2.0_f32, 4.0_f32, 2.5_f32, 0.08_f32, 2.0_f32, 0.0_f32);
    let mut use_smooth_proxy = false;
    let mut proxy_places: Vec<[f32; 3]> = Vec::new();
    let mut proxy_normals: Vec<[f32; 3]> = Vec::new();
    // 1. If chart count exceeds max_charts, relax angle/cost/straightness first to merge charts.
    if audit.uv_charts > max_charts {
        for &(nd, ns, mc, rnd, strw, mca) in &[
            (1.0_f32, 1.5_f32, 4.5_f32, 0.04_f32, 0.8_f32, 0.0_f32),
            (0.5, 1.0, 8.0, 0.02, 0.3, 0.0),
            (0.25, 0.6, 16.0, 0.01, 0.1, 0.0),
            (0.10, 0.3, 32.0, 0.005, 0.0, 0.0),
            (0.04, 0.12, 48.0, 0.002, 0.0, 0.0),
        ] {
            if let Ok((m2, c2, ch2, ex2, a2)) =
                run_once(&places, &normals, nd, ns, mc, rnd, strw, mca, &materials)
                && a2.uv_charts < audit.uv_charts
            {
                mesh = m2;
                charts = c2;
                chart = ch2;
                extent = ex2;
                audit = a2;
                best_params = (nd, ns, mc, rnd, strw, mca);
                if audit.uv_charts <= max_charts {
                    break;
                }
            }
        }
    }
    // 1b. If crisp >75-deg carved rims still split xatlas above max_charts, chart on a
    //     topologically identical Taubin-smoothed proxy (4 passes, then 14 passes for
    //     very sharp geological/carved overhangs) and apply the resulting UVs back
    //     verbatim onto the untouched crisp 3D vertices (zero geometry change).
    if audit.uv_charts > max_charts {
        for &(passes, lmb, mu, combos) in &[
            (
                4u32,
                0.35_f32,
                -0.36_f32,
                &[
                    (1.0_f32, 1.5_f32, 6.0_f32, 0.03_f32, 0.5_f32, 0.0_f32),
                    (0.35, 0.8, 16.0, 0.01, 0.1, 0.0),
                    (0.10, 0.3, 32.0, 0.005, 0.0, 0.0),
                ][..],
            ),
            (
                14u32,
                0.45_f32,
                -0.46_f32,
                &[
                    (0.20_f32, 0.45_f32, 24.0_f32, 0.008_f32, 0.05_f32, 0.0_f32),
                    (0.06, 0.18, 48.0, 0.003, 0.0, 0.0),
                    (0.02, 0.06, 96.0, 0.001, 0.0, 0.0),
                ][..],
            ),
        ] {
            if audit.uv_charts <= max_charts {
                break;
            }
            let smoothed = crate::from_views::taubin_smooth(input, passes, lmb, mu);
            let cand_places: Vec<[f32; 3]> = smoothed
                .corners
                .iter()
                .map(|c| {
                    std::array::from_fn::<_, 3, _>(|i| (c.place[i] - middle[i]) * (1000.0 / span))
                })
                .collect();
            let cand_normals: Vec<[f32; 3]> = smoothed.corners.iter().map(|c| c.normal).collect();
            for &(nd, ns, mc, rnd, strw, mca) in combos {
                if let Ok((m2, c2, ch2, ex2, a2)) = run_once(
                    &cand_places,
                    &cand_normals,
                    nd,
                    ns,
                    mc,
                    rnd,
                    strw,
                    mca,
                    &materials,
                ) && a2.uv_charts < audit.uv_charts
                {
                    mesh = m2;
                    charts = c2;
                    chart = ch2;
                    extent = ex2;
                    audit = a2;
                    best_params = (nd, ns, mc, rnd, strw, mca);
                    proxy_places = cand_places.clone();
                    proxy_normals = cand_normals.clone();
                    use_smooth_proxy = true;
                    if audit.uv_charts <= max_charts {
                        break;
                    }
                }
            }
        }
    }
    let active_places: &[[f32; 3]] = if use_smooth_proxy { &proxy_places } else { &places };
    let active_normals: &[[f32; 3]] = if use_smooth_proxy { &proxy_normals } else { &normals };
    // 2. If LSCM folded a small set of undercut triangles, detach ONLY those faces
    //    into separate xatlas face-material groups (leaving output materials untouched).
    //    Group edge-adjacent folded faces into connected patches first (passes 0..4)
    //    so a small pinched handle becomes 1 patch instead of N single-triangle charts.
    if audit.uv_overlap_pairs > 0 {
        let mut split_mats = materials.clone();
        let mut next_mat = split_mats.iter().copied().max().unwrap_or(0) + 1;
        let (mut nd, mut ns, mut mc, mut rnd, mut strw, mca) = best_params;
        for pass in 0..8 {
            let bad = check::overlapping_uv_faces(&mesh);
            if bad.is_empty() {
                break;
            }
            if pass >= 4 {
                nd = nd.min(0.4);
                ns = ns.min(0.8);
                mc = mc.max(16.0);
                rnd = rnd.min(0.01);
                strw = strw.min(0.1);
            }
            if pass < 4 {
                let bad_set: std::collections::HashSet<usize> = bad.iter().copied().collect();
                let mut e2f: std::collections::HashMap<[u32; 2], Vec<usize>> =
                    std::collections::HashMap::with_capacity(bad.len() * 3);
                for &fi in &bad {
                    let t = input.triangles[fi];
                    for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                        e2f.entry([a.min(b), a.max(b)]).or_default().push(fi);
                    }
                }
                let mut vis = std::collections::HashSet::with_capacity(bad.len());
                for &seed in &bad {
                    if !vis.insert(seed) {
                        continue;
                    }
                    let mat_id = next_mat;
                    next_mat += 1;
                    let mut q = std::collections::VecDeque::from([seed]);
                    while let Some(f) = q.pop_front() {
                        split_mats[f] = mat_id;
                        let t = input.triangles[f];
                        for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                            if let Some(nbrs) = e2f.get(&[a.min(b), a.max(b)]) {
                                for &nf in nbrs {
                                    if bad_set.contains(&nf) && vis.insert(nf) {
                                        q.push_back(nf);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for fi in bad {
                    split_mats[fi] = next_mat;
                    next_mat += 1;
                }
            }
            let (m2, c2, ch2, ex2, a2) = run_once(
                active_places,
                active_normals,
                nd,
                ns,
                mc,
                rnd,
                strw,
                mca,
                &split_mats,
            )?;
            mesh = m2;
            charts = c2;
            chart = ch2;
            extent = ex2;
            audit = a2;
            if is_good(&audit) {
                break;
            }
        }
        if audit.uv_overlap_pairs == 0 && audit.uv_charts > max_charts {
            for &(nd2, ns2, mc2, rnd2, str2) in &[
                (0.2_f32, 0.5_f32, 20.0_f32, 0.01_f32, 0.05_f32),
                (0.08, 0.25, 36.0, 0.005, 0.0),
            ] {
                if let Ok((m2, c2, ch2, ex2, a2)) = run_once(
                    active_places,
                    active_normals,
                    nd2,
                    ns2,
                    mc2,
                    rnd2,
                    str2,
                    0.0,
                    &split_mats,
                ) && a2.uv_overlap_pairs == 0
                    && a2.uv_charts < audit.uv_charts
                {
                    mesh = m2;
                    charts = c2;
                    chart = ch2;
                    extent = ex2;
                    audit = a2;
                    if audit.uv_charts <= max_charts {
                        break;
                    }
                }
            }
        }
    }
    if !is_good(&audit) {
        return Err(atlas_error(&format!(
            "{} uncharted faces, {} UV overlap pairs, {} faces outside the atlas, {} charts (max {})",
            audit.triangles - audit.uv_faces,
            audit.uv_overlap_pairs,
            audit.uv_outside_faces,
            audit.uv_charts,
            max_charts
        )));
    }

    // 3. When camera/focus importance weights are present, scale each UV chart by its
    //    target linear texel density and repack cleanly via xatlas::AddUvMesh.
    if has_weights && charts > 0 {
        let n_charts = charts as usize;
        let mut chart_w_sum = vec![0.0_f64; n_charts];
        let mut chart_area_sum = vec![0.0_f64; n_charts];
        let mut chart_ids = vec![0u32; mesh.triangles.len()];
        for (fi, tri) in mesh.triangles.iter().enumerate() {
            let cid = (chart[tri[0] as usize].max(0) as usize).min(n_charts - 1);
            chart_ids[fi] = cid as u32;
            let [a, b, c] = tri.map(|i| mesh.corners[i as usize].place);
            let area = 0.5 * f64::from(dot(cross(sub(b, a), sub(c, a)), cross(sub(b, a), sub(c, a))).sqrt());
            let w = area.max(1e-10);
            chart_w_sum[cid] += w * f64::from(face_scale[fi]);
            chart_area_sum[cid] += w;
        }
        let chart_scales: Vec<f32> = (0..n_charts)
            .map(|cid| {
                if chart_area_sum[cid] > 0.0 {
                    (chart_w_sum[cid] / chart_area_sum[cid]) as f32
                } else {
                    1.0
                }
            })
            .collect();
        let scaled_uvs: Vec<[f32; 2]> = mesh
            .corners
            .iter()
            .enumerate()
            .map(|(vi, c)| {
                let cid = (chart[vi].max(0) as usize).min(n_charts - 1);
                let s = chart_scales[cid] * 1000.0;
                [c.uv[0] * s, c.uv[1] * s]
            })
            .collect();
        let mut info = [0u32; 4];
        let repacked = unsafe {
            model_atlas_repack_uvs(
                scaled_uvs.as_flattened().as_ptr(),
                mesh.corners.len() as u32,
                mesh.triangles.as_flattened().as_ptr(),
                (mesh.triangles.len() * 3) as u32,
                chart_ids.as_ptr(),
                size,
                padding,
                info.as_mut_ptr(),
            )
        };
        if !repacked.is_null() {
            let [rw, rh, rverts, rcharts] = info;
            let mut rtris = vec![[0u32; 3]; mesh.triangles.len()];
            let mut rsrc = vec![0u32; rverts as usize];
            let mut ruv = vec![[0.0_f32; 2]; rverts as usize];
            let mut rchart = vec![-1_i32; rverts as usize];
            unsafe {
                model_atlas_copy(
                    repacked,
                    rtris.as_flattened_mut().as_mut_ptr(),
                    rsrc.as_mut_ptr(),
                    ruv.as_flattened_mut().as_mut_ptr(),
                    rchart.as_mut_ptr(),
                );
            }
            if !rchart.iter().any(|&i| i < 0)
                && !rsrc.iter().any(|&i| i as usize >= mesh.corners.len())
            {
                let rext = rw.max(rh) as f32 + 2.0 * padding as f32;
                let mut rmesh = mesh.clone();
                rmesh.triangles = rtris;
                rmesh.corners = rsrc
                    .iter()
                    .zip(&ruv)
                    .map(|(&i, &uv)| {
                        let mut c = mesh.corners[i as usize];
                        c.uv = uv.map(|v| (v + padding as f32) / rext);
                        c
                    })
                    .collect();
                if !mesh.patterns.is_empty() {
                    rmesh.patterns = rsrc.iter().map(|&i| mesh.patterns[i as usize]).collect();
                }
                let raudit = check(&rmesh, size);
                if raudit.uv_faces == raudit.triangles
                    && raudit.uv_overlap_pairs == 0
                    && raudit.uv_outside_faces == 0
                {
                    mesh = rmesh;
                    charts = rcharts;
                    chart = rchart;
                    extent = rext;
                    audit = raudit;
                }
            }
        }
    }

    let (focus_tpm, rest_tpm) = if has_weights {
        let mut f_uv = 0.0_f64;
        let mut f_3d = 0.0_f64;
        let mut r_uv = 0.0_f64;
        let mut r_3d = 0.0_f64;
        let s2 = f64::from(size) * f64::from(size);
        for (fi, tri) in mesh.triangles.iter().enumerate() {
            let [a, b, c] = tri.map(|i| mesh.corners[i as usize].place);
            let n = cross(sub(b, a), sub(c, a));
            let a3 = 0.5 * f64::from(dot(n, n).sqrt());
            let u = tri.map(|i| mesh.corners[i as usize].uv.map(f64::from));
            let auv = 0.5 * ((u[1][0] - u[0][0]) * (u[2][1] - u[0][1]) - (u[1][1] - u[0][1]) * (u[2][0] - u[0][0])).abs() * s2;
            if face_in_focus[fi] {
                f_uv += auv;
                f_3d += a3;
            } else {
                r_uv += auv;
                r_3d += a3;
            }
        }
        (
            (f_3d > 1e-10).then(|| (f_uv / f_3d).sqrt()),
            (r_3d > 1e-10).then(|| (r_uv / r_3d).sqrt()),
        )
    } else {
        (None, None)
    };

    if let Some(layout_path) = layout {
        let mut pixels = vec![[25, 30, 36, 255]; (size * size) as usize];
        for triangle in &mesh.triangles {
            let tri = triangle.map(|i| {
                let [x, y] = mesh.corners[i as usize].uv;
                [x * size as f32, y * size as f32, 0.0]
            });
            let tag = (chart[triangle[0] as usize] as u32)
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add(0x7365_8AC3);
            let shade = |shift: u32| (75_u32 + ((tag >> shift) & 127)) as u8;
            raster_triangle(size, tri, |i, bary| {
                let edge = (0..3).any(|j| bary[j] < 0.025);
                pixels[i] = if edge {
                    [77, 85, 94, 255]
                } else {
                    [shade(0), shade(8), shade(16), 255]
                };
            });
        }
        save(layout_path, &png([size; 2], pixels.as_flattened())?)?;
    }
    Ok((
        mesh,
        Atlas {
            charts,
            size,
            texels_per_metre: audit.texels_per_metre.unwrap_or_default(),
            focus_texels_per_metre: focus_tpm,
            rest_texels_per_metre: rest_tpm,
            padding_texels: size as f32 * padding as f32 / extent,
        },
    ))
}

pub(crate) fn atlas_size(size: u32) -> Result<(), Error> {
    if !(64..=4096).contains(&size) {
        return Err(refused(
            "atlas and view sizes must be between 64 and 4096 pixels",
            "pass --size N",
        ));
    }
    Ok(())
}

fn atlas_error(why: &str) -> Error {
    refused(
        format!("xatlas could not produce a single, complete, non-overlapping atlas: {why}"),
        "inspect degenerate or touching faces with rendom model check and try a cleaned mesh",
    )
}
