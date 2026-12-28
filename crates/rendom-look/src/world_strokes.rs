//! Baked multi-step surface and sky-dome paint layers (`film.picture_strokes`) for realtime styled rendering.
//!
//! Strokes are painted in world/surface space by `rendom-brush` and baked once into discrete-LOD
//! surface layers plus an equirectangular sky dome. Zero per-frame CPU work and zero bindings when absent.

use crate::look::Bind;
use bytemuck::NoUninit;
use rendom_core::{Error, Failure};
use rendom_gpu::{Buffer, Device};
use rendom_graph::{BufferId, Graph};
use rendom_mesh::Picture;
use rendom_scene::FrameState;
use rendom_shader::ShaderSource;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
pub(crate) struct PaintLayerInfo {
    sky_size: [u32; 2],
    surf_size: [u32; 2],
    bounds_xy: [f32; 4],
    step_depth_m: f32,
    strength: f32,
    has_fine: u32,
    _pad: u32,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PaintLayerManifest {
    PaintLayer {
        #[serde(default)]
        sky_png: Option<String>,
        #[serde(default)]
        surface_coarse_png: Option<String>,
        #[serde(default)]
        surface_fine_png: Option<String>,
        bounds_xy: [f32; 4],
        #[serde(default = "default_step_depth")]
        step_depth_m: f32,
        #[serde(default = "default_one")]
        strength: f32,
    },
}

fn default_one() -> f32 {
    1.0
}
fn default_step_depth() -> f32 {
    44.0
}

/// Loaded baked surface + sky paint-layer data held by `styles::Last`.
pub(crate) struct WorldStrokeAsset {
    info: PaintLayerInfo,
    sky_px: Vec<u32>,
    surf_coarse_px: Vec<u32>,
    surf_fine_px: Vec<u32>,
    gpu_sky: Option<Buffer>,
    gpu_coarse: Option<Buffer>,
    gpu_fine: Option<Buffer>,
}

impl WorldStrokeAsset {
    /// Loads `film.picture_strokes` (`kind: "paint_layer"`) relative to `folder`.
    pub fn load(folder: &Path, file: &str) -> Result<Self, Error> {
        let path = folder.join(file);
        let text = std::fs::read_to_string(&path).map_err(|e| {
            Error::new(
                Failure::NotFound,
                "look.no_strokes",
                format!("could not read film.picture_strokes {}: {e}", path.display()),
                "generate the paint-layer manifest or remove film.picture_strokes",
            )
        })?;
        let manifest: PaintLayerManifest = serde_json::from_str(&text).map_err(|e| {
            Error::new(
                Failure::Refused,
                "look.bad_strokes",
                format!("invalid film.picture_strokes {}: {e}", path.display()),
                "supply a valid paint_layer JSON manifest",
            )
        })?;
        let base_dir = path.parent().unwrap_or(folder);
        let PaintLayerManifest::PaintLayer {
            sky_png,
            surface_coarse_png,
            surface_fine_png,
            bounds_xy,
            step_depth_m,
            strength,
        } = manifest;

        let load_packed = |rel: Option<&str>| -> Result<([u32; 2], Vec<u32>), Error> {
            let Some(r) = rel else {
                return Ok(([0, 0], vec![0u32]));
            };
            let p = base_dir.join(r);
            let bytes = std::fs::read(&p).map_err(|e| {
                Error::new(
                    Failure::NotFound,
                    "look.no_paint_layer",
                    format!("could not read paint layer {}: {e}", p.display()),
                    "check the relative PNG path inside film.picture_strokes",
                )
            })?;
            let pic = Picture::decode(r, &bytes)?;
            let mut packed = Vec::with_capacity((pic.size[0] as usize) * (pic.size[1] as usize));
            for c in pic.pixels.chunks_exact(4) {
                packed.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok((pic.size, packed))
        };
        let (sky_size, sky_px) = load_packed(sky_png.as_deref())?;
        let (surf_size, surf_coarse_px) = load_packed(surface_coarse_png.as_deref())?;
        let (fine_size, surf_fine_px) = load_packed(surface_fine_png.as_deref())?;
        let has_fine = u32::from(fine_size == surf_size && surf_size[0] > 0);
        let inv_x = 1.0 / (bounds_xy[2] - bounds_xy[0]).max(1e-4);
        let inv_y = 1.0 / (bounds_xy[3] - bounds_xy[1]).max(1e-4);
        Ok(Self {
            info: PaintLayerInfo {
                sky_size,
                surf_size,
                bounds_xy: [bounds_xy[0], bounds_xy[1], inv_x, inv_y],
                step_depth_m,
                strength,
                has_fine,
                _pad: 0,
            },
            sky_px,
            surf_coarse_px,
            surf_fine_px,
            gpu_sky: None,
            gpu_coarse: None,
            gpu_fine: None,
        })
    }

    /// Adds the compile-time `HAS_PAINT_LAYER` macro to the style shader.
    pub fn define_on(&self, src: ShaderSource) -> ShaderSource {
        src.define("HAS_PAINT_LAYER", 1)
    }

    /// Uploads static sky and surface paint-layer buffers to VRAM once (zero per-frame upload).
    pub fn upload_static(&mut self, gpu: &Device) -> Result<(), Error> {
        let up_err = |e: rendom_gpu::Error| {
            Error::new(
                Failure::Refused,
                "look.upload_strokes",
                format!("failed to upload paint layer to GPU: {e}"),
                "check available GPU memory",
            )
        };
        if self.gpu_sky.is_none() {
            self.gpu_sky = Some(gpu.upload("paint layer sky", &self.sky_px).map_err(up_err)?);
            self.gpu_coarse = Some(
                gpu.upload("paint layer surface coarse", &self.surf_coarse_px)
                    .map_err(up_err)?,
            );
            self.gpu_fine = Some(
                gpu.upload("paint layer surface fine", &self.surf_fine_px)
                    .map_err(up_err)?,
            );
        }
        Ok(())
    }

    /// Prepares GPU buffer handles for the current frame pass (zero per-frame CPU work).
    pub fn prepare(&self, g: &mut Graph, _state: &FrameState, _size: [u32; 2]) -> PreparedStrokes {
        let sky_b = match &self.gpu_sky {
            Some(b) => g.buffer(b),
            None => crate::look::list(g, "paint layer sky", &self.sky_px),
        };
        let coarse_b = match &self.gpu_coarse {
            Some(b) => g.buffer(b),
            None => crate::look::list(g, "paint layer coarse", &self.surf_coarse_px),
        };
        let fine_b = match &self.gpu_fine {
            Some(b) => g.buffer(b),
            None => crate::look::list(g, "paint layer fine", &self.surf_fine_px),
        };
        PreparedStrokes {
            info: self.info,
            sky_b,
            coarse_b,
            fine_b,
        }
    }
}

/// Prepared GPU buffer handles bound inside `Bind::new(...)`.
pub(crate) struct PreparedStrokes {
    info: PaintLayerInfo,
    sky_b: BufferId,
    coarse_b: BufferId,
    fine_b: BufferId,
}

impl PreparedStrokes {
    /// Binds paint-layer buffers to the style compute pass.
    pub fn bind<'a, 'b>(self, pass: Bind<'a, 'b>) -> Bind<'a, 'b> {
        pass.constants("paint_layer_info", &self.info)
            .read("paint_sky_px", self.sky_b)
            .read("paint_surf_coarse_px", self.coarse_b)
            .read("paint_surf_fine_px", self.fine_b)
    }
}
