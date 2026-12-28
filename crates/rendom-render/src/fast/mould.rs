//! CPU loaders for author-steered air volumes:
//! - Painted 2D weather/coverage/height/type maps (`.png` -> `Rgba8` `Texture2D`)
//! - 3D model moulds (`.glb` / `.gltf` -> `64^3` signed-distance `R16Float` `Texture3D`)
//! - Stored 3D density grids (`.rvol` -> `R16Float` `Texture3D`)

use rayon::prelude::*;
use rendom_core::math::Vec3;
use rendom_core::{Error, Failure};
use rendom_gpu::{Device, Format, Image, ImageDesc};
use rendom_image::PixelFormat;
use rendom_scene::{Build, Scene};
use std::path::Path;

/// Loaded GPU textures shared by all active volumes in a scene (with tiny 1x1 / 2x2x2 dummies when unused).
pub(crate) struct VolumeAssets {
    pub weather_map: Image,
    pub mould_tex: Image,
    pub has_weather: bool,
    pub has_mould: bool,
    pub is_grid: bool,
}

impl VolumeAssets {
    pub(crate) fn load(gpu: &Device, scene: &Scene, folder: &Path) -> Result<Self, Error> {
        let mut map_path = None;
        let mut mould_path = None;
        let mut grid_path = None;
        for obj in scene.by_name() {
            if obj.hidden {
                continue;
            }
            if let Build::Volume {
                map, mould, grid, ..
            } = &obj.build
            {
                if map_path.is_none() && let Some(f) = map {
                    map_path = Some(folder.join(&f.file));
                }
                if mould_path.is_none() && let Some(f) = mould {
                    mould_path = Some(folder.join(&f.file));
                }
                if grid_path.is_none() && let Some(f) = grid {
                    grid_path = Some(folder.join(&f.file));
                }
            }
        }

        let (weather_map, has_weather) = match map_path {
            Some(path) => (upload_weather_png(gpu, &path)?, true),
            None => (upload_dummy_2d(gpu)?, false),
        };

        let (mould_tex, has_mould, is_grid) = if let Some(path) = mould_path {
            (upload_mould_glb(gpu, &path)?, true, false)
        } else if let Some(path) = grid_path {
            (upload_rvol_grid(gpu, &path)?, true, true)
        } else {
            (upload_dummy_3d(gpu)?, false, false)
        };

        Ok(Self {
            weather_map,
            mould_tex,
            has_weather,
            has_mould,
            is_grid,
        })
    }
}

fn gpu_err(e: rendom_gpu::Error) -> Error {
    Error::new(Failure::Engine, "air.gpu", e.message, e.next_step)
}

fn upload_image_bytes(gpu: &Device, name: &str, desc: ImageDesc, bytes: &[u8]) -> Result<Image, Error> {
    let img = gpu.image(name, desc).map_err(gpu_err)?;
    let staging = gpu.upload(&format!("{name} upload"), bytes).map_err(gpu_err)?;
    let mut cmd = gpu.commands().map_err(gpu_err)?;
    cmd.copy_buffer_to_image(&staging, &img).map_err(gpu_err)?;
    gpu.submit(cmd).map_err(gpu_err)?;
    Ok(img)
}

fn upload_dummy_2d(gpu: &Device) -> Result<Image, Error> {
    upload_image_bytes(
        gpu,
        "air dummy weather",
        ImageDesc::new(1, 1, Format::Rgba8),
        &[255u8, 255, 128, 255],
    )
}

fn upload_dummy_3d(gpu: &Device) -> Result<Image, Error> {
    let data = [1.0f32; 8];
    upload_image_bytes(
        gpu,
        "air dummy mould",
        ImageDesc::volume(2, 2, 2, Format::R32Float),
        bytemuck::cast_slice(&data),
    )
}

fn upload_weather_png(gpu: &Device, path: &Path) -> Result<Image, Error> {
    let img = rendom_output::read_png(path).map_err(|e| {
        Error::new(
            Failure::Refused,
            "air.map_invalid",
            format!("cannot read weather map PNG \"{}\": {e}", path.display()),
            "provide a valid PNG image in build.map.file",
        )
    })?;
    let w = img.width();
    let h = img.height();
    let pixels = (w as usize) * (h as usize);
    let mut rgba = Vec::with_capacity(pixels * 4);
    match img.format() {
        PixelFormat::Rgba8 => {
            if let Some(raw) = img.pixels().as_u8() {
                rgba.extend_from_slice(raw);
            }
        }
        PixelFormat::Rgb8 => {
            if let Some(raw) = img.pixels().as_u8() {
                for px in raw.chunks_exact(3) {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
        }
        PixelFormat::R8 => {
            if let Some(raw) = img.pixels().as_u8() {
                for &g in raw {
                    rgba.extend_from_slice(&[g, 200, 128, 255]);
                }
            }
        }
        PixelFormat::Rg8 => {
            if let Some(raw) = img.pixels().as_u8() {
                for px in raw.chunks_exact(2) {
                    rgba.extend_from_slice(&[px[0], 200, 128, px[1]]);
                }
            }
        }
        PixelFormat::Rgba16 => {
            if let Some(raw) = img.pixels().as_u16() {
                for px in raw.chunks_exact(4) {
                    rgba.extend_from_slice(&[(px[0] >> 8) as u8, (px[1] >> 8) as u8, (px[2] >> 8) as u8, (px[3] >> 8) as u8]);
                }
            }
        }
        PixelFormat::Rgb16 => {
            if let Some(raw) = img.pixels().as_u16() {
                for px in raw.chunks_exact(3) {
                    rgba.extend_from_slice(&[(px[0] >> 8) as u8, (px[1] >> 8) as u8, (px[2] >> 8) as u8, 255]);
                }
            }
        }
        PixelFormat::R16 => {
            if let Some(raw) = img.pixels().as_u16() {
                for &g in raw {
                    rgba.extend_from_slice(&[(g >> 8) as u8, 200, 128, 255]);
                }
            }
        }
        other => {
            return Err(Error::new(
                Failure::Refused,
                "air.map_invalid",
                format!("unsupported weather map format {other:?} in \"{}\"", path.display()),
                "save the weather map as 8-bit or 16-bit RGB/RGBA/Grayscale PNG",
            ));
        }
    }
    upload_image_bytes(gpu, "air weather map", ImageDesc::new(w, h, Format::Rgba8), &rgba)
}

/// Loads a `.rvol` binary 3D density grid:
/// Header: magic `b"RVOL"`, `u32 nx, ny, nz` (little-endian), followed by `nx*ny*nz` `f32` densities in `[0, 1]`.
fn upload_rvol_grid(gpu: &Device, path: &Path) -> Result<Image, Error> {
    let bytes = std::fs::read(path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "air.grid_missing",
            format!("cannot read 3D grid \"{}\": {e}", path.display()),
            "check build.grid.file",
        )
    })?;
    if bytes.len() < 16 || &bytes[0..4] != b"RVOL" {
        return Err(Error::new(
            Failure::Refused,
            "air.grid_invalid",
            format!("\"{}\" is not a valid RVOL 3D grid", path.display()),
            "write 4-byte magic 'RVOL', three little-endian u32 dims, and f32 densities",
        ));
    }
    let nx = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let ny = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let nz = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let count = (nx as usize) * (ny as usize) * (nz as usize);
    if nx == 0 || ny == 0 || nz == 0 || bytes.len() < 16 + count * 4 {
        return Err(Error::new(
            Failure::Refused,
            "air.grid_invalid",
            format!("3D grid \"{}\" dimensions {nx}x{ny}x{nz} do not match byte size", path.display()),
            "ensure the file has nx*ny*nz little-endian f32 values after the 16-byte header",
        ));
    }
    let mut vals = Vec::with_capacity(count);
    for chunk in bytes[16..16 + count * 4].chunks_exact(4) {
        vals.push(f32::from_le_bytes(chunk.try_into().unwrap()).clamp(0.0, 64.0));
    }
    upload_image_bytes(
        gpu,
        "air 3d grid",
        ImageDesc::volume(nx, ny, nz, Format::R32Float),
        bytemuck::cast_slice(&vals),
    )
}

/// Voxelizes any `.glb` / `.gltf` mesh into a normalized `64^3` `R32Float` 3D signed-distance field
/// (negative inside the mesh, positive outside, normalized to `[-1, 1]` over the mesh's AABB).
fn upload_mould_glb(gpu: &Device, path: &Path) -> Result<Image, Error> {
    let mesh = rendom_mesh::Mesh::read(path)?;
    if mesh.triangles.is_empty() {
        return upload_dummy_3d(gpu);
    }
    let lo = mesh.bounds[0];
    let hi = mesh.bounds[1];
    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let half = [
        (0.5 * (hi[0] - lo[0])).max(1e-4),
        (0.5 * (hi[1] - lo[1])).max(1e-4),
        (0.5 * (hi[2] - lo[2])).max(1e-4),
    ];
    let pad = 1.12;
    let inv_half = [1.0 / (half[0] * pad), 1.0 / (half[1] * pad), 1.0 / (half[2] * pad)];

    let tris: Vec<[Vec3; 3]> = mesh
        .triangles
        .iter()
        .map(|&[i0, i1, i2]| {
            let norm = |p: Vec3| -> Vec3 {
                [
                    (p[0] - center[0]) * inv_half[0],
                    (p[1] - center[1]) * inv_half[1],
                    (p[2] - center[2]) * inv_half[2],
                ]
            };
            [
                norm(mesh.corners[i0 as usize].place),
                norm(mesh.corners[i1 as usize].place),
                norm(mesh.corners[i2 as usize].place),
            ]
        })
        .collect();

    const N: usize = 64;
    let voxels: Vec<f32> = (0..(N * N * N))
        .into_par_iter()
        .map(|idx| {
            let x = idx % N;
            let y = (idx / N) % N;
            let z = idx / (N * N);
            let p = [
                ((x as f32 + 0.5) / N as f32) * 2.0 - 1.0,
                ((y as f32 + 0.5) / N as f32) * 2.0 - 1.0,
                ((z as f32 + 0.5) / N as f32) * 2.0 - 1.0,
            ];
            mesh_signed_distance(p, &tris).clamp(-2.0, 2.0)
        })
        .collect();

    upload_image_bytes(
        gpu,
        "air mould sdf",
        ImageDesc::volume(N as u32, N as u32, N as u32, Format::R32Float),
        bytemuck::cast_slice(&voxels),
    )
}

#[inline]
fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Exact unsigned distance to triangle + generalized solid-angle winding number sign (Jacobson et al. 2013):
/// works cleanly even on meshes with minor seams or non-manifold edges!
fn mesh_signed_distance(p: Vec3, tris: &[[Vec3; 3]]) -> f32 {
    let mut min_d2 = f32::INFINITY;
    let mut winding = 0.0_f32;
    for &[a, b, c] in tris {
        let d2 = point_tri_dist2(p, a, b, c);
        if d2 < min_d2 {
            min_d2 = d2;
        }
        // Van Oosterom & Strackee solid angle formula for winding number.
        let va = sub3(a, p);
        let vb = sub3(b, p);
        let vc = sub3(c, p);
        let la = dot3(va, va).sqrt();
        let lb = dot3(vb, vb).sqrt();
        let lc = dot3(vc, vc).sqrt();
        let num = dot3(va, cross3(vb, vc));
        let den = la * lb * lc + dot3(va, vb) * lc + dot3(vb, vc) * la + dot3(vc, va) * lb;
        winding += 2.0 * num.atan2(den);
    }
    let dist = min_d2.sqrt();
    // |winding| > 2*PI means inside (works for both CW and CCW closed shells).
    if winding.abs() > std::f32::consts::TAU * 0.5 {
        -dist
    } else {
        dist
    }
}

fn point_tri_dist2(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dot3(ap, ap);
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dot3(bp, bp);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        let d = sub3(p, q);
        return dot3(d, d);
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dot3(cp, cp);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        let d = sub3(p, q);
        return dot3(d, d);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub3(c, b);
        let q = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        let d = sub3(p, q);
        return dot3(d, d);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    let d = sub3(p, q);
    dot3(d, d)
}
