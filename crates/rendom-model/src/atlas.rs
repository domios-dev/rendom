use crate::check;
use crate::view::raster_triangle;
use crate::{png, refused, save};
use rendom_core::Error;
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
    fn model_atlas_copy(
        atlas: *mut c_void,
        indices: *mut u32,
        source: *mut u32,
        uv: *mut f32,
        chart: *mut i32,
    );
}

#[derive(Debug, Serialize)]
pub struct Atlas {
    pub charts: u32,
    pub size: u32,
    pub texels_per_metre: f64,
    pub padding_texels: f32,
}

pub fn unwrap(
    input: &Mesh,
    size: u32,
    padding: u32,
    layout: &Path,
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
    let mut materials = vec![0; input.triangles.len()];
    for part in &input.parts {
        let start = part.first as usize;
        materials[start..start + part.count as usize].fill(part.material);
    }
    let vertices =
        u32::try_from(places.len()).map_err(|_| atlas_error("too many vertices or indices"))?;
    let count = u32::try_from(input.triangles.as_flattened().len())
        .map_err(|_| atlas_error("too many vertices or indices"))?;
    let max_charts = (input.triangles.len() / 50).max(64);

    // Try smooth angle-merged settings first; if folded overhangs cause UV overlaps,
    // surgically detach only the overlapping triangles (via temporary xatlas face IDs)
    // so the rest of the mesh keeps its large, clean, angle-merged charts.
    let run_once = |normal_dev: f32,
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
                places.as_flattened().as_ptr(),
                normals.as_flattened().as_ptr(),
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
        run_once(2.0, 4.0, 2.5, 0.08, 2.0, 0.0, &materials)?;
    let is_good = |a: &check::Check| {
        a.uv_faces == a.triangles
            && a.uv_overlap_pairs == 0
            && a.uv_outside_faces == 0
            && a.uv_charts <= max_charts
    };
    let mut best_params = (2.0_f32, 4.0_f32, 2.5_f32, 0.08_f32, 2.0_f32, 0.0_f32);
    // 1. If chart count exceeds max_charts, relax angle/cost/straightness first to merge charts.
    if audit.uv_charts > max_charts {
        for &(nd, ns, mc, rnd, strw, mca) in &[
            (1.0_f32, 1.5_f32, 4.5_f32, 0.04_f32, 0.8_f32, 0.0_f32),
            (0.5, 1.0, 8.0, 0.02, 0.3, 0.0),
            (0.25, 0.6, 16.0, 0.01, 0.1, 0.0),
            (0.10, 0.3, 32.0, 0.005, 0.0, 0.0),
        ] {
            if let Ok((m2, c2, ch2, ex2, a2)) = run_once(nd, ns, mc, rnd, strw, mca, &materials)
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
    // 2. If LSCM folded a small set of undercut triangles, detach ONLY those faces
    //    into separate xatlas face-material groups (leaving output materials untouched).
    //    If folds persist after 4 passes, also relax chart merging on remaining faces so
    //    carved capitals, vases, and rocks unwrap cleanly in one go.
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
            for fi in bad {
                split_mats[fi] = next_mat;
                next_mat += 1;
            }
            let (m2, c2, ch2, ex2, a2) = run_once(nd, ns, mc, rnd, strw, mca, &split_mats)?;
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
                if let Ok((m2, c2, ch2, ex2, a2)) =
                    run_once(nd2, ns2, mc2, rnd2, str2, 0.0, &split_mats)
                    && a2.uv_overlap_pairs == 0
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
    save(layout, &png([size; 2], pixels.as_flattened())?)?;
    Ok((
        mesh,
        Atlas {
            charts,
            size,
            texels_per_metre: audit.texels_per_metre.unwrap_or_default(),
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
