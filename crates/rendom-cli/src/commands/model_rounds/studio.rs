use crate::commands::draw::open_gpu;
use crate::commands::model_formula::open_distance_field;
use crate::commands::words::Words;
use rendom_core::math::{Vec3, cross, dot, normalize, sub};
use rendom_core::{Error, Failure, FilmTime, FrameRate, Strikes, Tick};
use rendom_gpu::Device;
use rendom_mesh::{Bytes, Mesh};
use rendom_render::field::Field;
use rendom_render::{Cache, FileFormat, Film, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::json;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Grazing key light direction matching the workshop studio proof (`formula-heavy-pair.png`).
pub(super) const GRAZING_LIGHT: Vec3 = [-0.82, -0.23, 0.42];

/// Additional grazing probe lights used to measure multi-light shading difference on GPU renders.
pub(super) const PROBE_LIGHTS: [Vec3; 2] = [[0.82, -0.23, 0.42], [-0.22, -0.82, 0.53]];

pub(super) fn rms_luma_diff(a: &[[u8; 3]], b: &[[u8; 3]]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let luma = |rgb: [u8; 3]| {
        (0.2126 * f32::from(rgb[0]) + 0.7152 * f32::from(rgb[1]) + 0.0722 * f32::from(rgb[2]))
            / 255.0
    };
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(&p, &q)| {
            let d = f64::from(luma(p) - luma(q));
            d * d
        })
        .sum();
    (sum / a.len() as f64).sqrt() as f32
}

pub(super) struct FormulaCache {
    pub(super) function: String,
    pub(super) file: PathBuf,
    pub(super) origin: Vec3,
    pub(super) field: Field,
}

/// Persistent GPU device, render cache, and optional compiled formula field shared across
/// every panel in a round (and across rounds in `rendom serve`).
#[derive(Default)]
pub(super) struct Studio {
    gpu: Option<Device>,
    cache: Cache,
    formula: Option<FormulaCache>,
}

impl Studio {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn gpu(&mut self) -> Result<Device, Error> {
        if let Some(gpu) = &self.gpu {
            return Ok(gpu.clone());
        }
        let gpu = open_gpu()?;
        self.gpu = Some(gpu.clone());
        Ok(gpu)
    }

    pub(super) fn open_formula(
        &mut self,
        function: &str,
        file: &Path,
        origin: Vec3,
    ) -> Result<&mut FormulaCache, Error> {
        let reuse = self
            .formula
            .as_ref()
            .is_some_and(|f| f.function == function && f.file == file);
        if reuse {
            let entry = self.formula.as_mut().expect("checked reuse");
            entry.origin = origin;
            return Ok(entry);
        }
        let gpu = self.gpu()?;
        let field = open_distance_field(&gpu, function, file)?;
        self.formula = Some(FormulaCache {
            function: function.to_owned(),
            file: file.to_path_buf(),
            origin,
            field,
        });
        Ok(self.formula.as_mut().expect("just inserted"))
    }

    /// Render a mesh with RENDOM's path-traced studio lighting (reusing shaders and buffers).
    pub(super) fn render_grazing(
        &mut self,
        glb_path: &Path,
        mesh: &Mesh,
        size: [u32; 2],
        light_dir: Vec3,
        samples: u32,
    ) -> Result<Vec<[u8; 3]>, Error> {
        let own = mesh.size().map(|v| f64::from(v).max(1e-4));
        let scale = own[2].max(own[0].max(own[1]) * 1.15) / 1.9878;
        let target_z = 0.51 * own[2];
        let cam_pos = [
            1.828767228126526 * scale,
            -4.253871595859528 * scale,
            target_z + 1.033651042 * scale,
        ];
        self.render_camera(
            glb_path,
            mesh,
            size,
            light_dir,
            cam_pos,
            [0.0, 0.0, target_z],
            34.0,
            samples,
        )
    }

    /// Render a close-up 4x crop around one bevel/joint spot using the same cached GPU pipeline.
    pub(super) fn render_bevel_crop(
        &mut self,
        glb_path: &Path,
        mesh: &Mesh,
        size: [u32; 2],
        light_dir: Vec3,
        cam_world: Vec3,
        target_world: Vec3,
        vfov_deg: f64,
        samples: u32,
    ) -> Result<Vec<[u8; 3]>, Error> {
        self.render_camera(
            glb_path,
            mesh,
            size,
            light_dir,
            cam_world.map(f64::from),
            target_world.map(f64::from),
            vfov_deg,
            samples,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_camera(
        &mut self,
        glb_path: &Path,
        mesh: &Mesh,
        size: [u32; 2],
        light_dir: Vec3,
        cam_pos: [f64; 3],
        target: [f64; 3],
        vfov_deg: f64,
        samples: u32,
    ) -> Result<Vec<[u8; 3]>, Error> {
        let gpu = self.gpu()?;
        let folder = glb_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let file_name = glb_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                Error::new(
                    Failure::Engine,
                    "model.round",
                    format!("{}: invalid GLB filename", glb_path.display()),
                    "use a UTF-8 filename for the candidate GLB",
                )
            })?;
        let bytes = Bytes::read(glb_path)?;
        let digest = rendom_mesh::digest(&bytes);
        let own = mesh.size().map(|v| f64::from(v).max(1e-4));
        let scene_json = json!({
            "schema": "rendom.scene/1",
            "name": "model_round_studio",
            "frame": [size[0], size[1]],
            "looks": {
                "earth": {
                    "kind": "material.plain",
                    "values": {"colour": [0.05, 0.05, 0.06], "roughness": 0.7}
                },
                "sun": {
                    "kind": "light.key",
                    "values": {
                        "colour": [1.0, 0.93, 0.84],
                        "direction": [light_dir[0], light_dir[1], light_dir[2]],
                        "strength": 2.5
                    }
                }
            },
            "objects": [
                {
                    "name": "ground",
                    "class": "stage",
                    "size": [300, 300, 1],
                    "at": [0, 0, -0.5],
                    "look": "earth"
                },
                {
                    "name": "prop",
                    "class": "free",
                    "size": [own[0], own[1], own[2]],
                    "build": {
                        "kind": "mesh",
                        "digest": digest,
                        "file": file_name
                    },
                    "at": [0.0, 0.0, 0.5 * own[2]],
                    "size_reason": "the size of its mesh"
                }
            ],
            "seed": 1,
            "shots": [
                {
                    "name": "s1",
                    "camera": [{
                        "at": 0,
                        "pos": cam_pos,
                        "target": target,
                        "vfov": vfov_deg
                    }],
                    "from": 0,
                    "to": 2
                }
            ]
        });
        let scene = Scene::read("studio.scene.json", &scene_json.to_string())?;
        let time = FilmTime {
            rate: FrameRate::new(24, 1)?,
            end: Tick(48000),
            strikes: Strikes::default(),
        };
        let film = Film {
            scene: &scene,
            time: &time,
            folder,
            rows: None,
        };
        let quality = Quality {
            size,
            samples,
            half_size: BTreeSet::new(),
            denoise: false,
            file: FileFormat::Png8Fast,
            way: rendom_render::Way::Full,
        };
        let mut renderer = Renderer::new_with_cache(&gpu, film, &quality, &mut self.cache)?;
        let started = renderer.start(0)?;
        let drawn = renderer.finish(started)?;
        renderer.recycle(&gpu, &mut self.cache);
        let rgb = drawn.picture.to_srgb_rgb_f32().map_err(|e| {
            Error::new(
                Failure::Engine,
                "model.round",
                format!("could not read rendered pixels: {e}"),
                "retry with --cpu if the GPU driver failed",
            )
        })?;
        Ok(rgb
            .into_iter()
            .map(|c| c.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8))
            .collect())
    }
}

/// Light direction circling 360 degrees in 8 equal steps at grazing elevation.
pub(super) fn turning_light_dir(step: u32) -> Vec3 {
    let base_azimuth = (-0.23_f32).atan2(-0.82_f32);
    let angle = base_azimuth + (step as f32) * std::f32::consts::FRAC_PI_4;
    let elev = 0.42_f32;
    let horiz = (1.0 - elev * elev).sqrt();
    let (sin, cos) = angle.sin_cos();
    [horiz * cos, horiz * sin, elev]
}

/// Project a 3D mesh-space point into the square `Studio::render_grazing` image.
pub(super) fn project_studio_point(mesh: &Mesh, point: Vec3, size: u32) -> Option<[f32; 2]> {
    let own = mesh.size().map(|v| v.max(1e-4));
    let mid = mesh.middle();
    let world = [
        point[0] - mid[0],
        point[1] - mid[1],
        point[2] - mid[2] + 0.5 * own[2],
    ];
    let scale = own[2].max(own[0].max(own[1]) * 1.15) / 1.9878;
    let target_z = 0.51 * own[2];
    let cam = [
        1.8287672 * scale,
        -4.2538716 * scale,
        target_z + 1.033651 * scale,
    ];
    let target = [0.0, 0.0, target_z];
    let fwd = normalize(sub(target, cam));
    let right = normalize(cross(fwd, [0.0, 0.0, 1.0]));
    let up = cross(right, fwd);
    let rel = sub(world, cam);
    let z = dot(rel, fwd);
    if z <= 1e-4 {
        return None;
    }
    let tan_half = (17.0_f32).to_radians().tan();
    let nx = dot(rel, right) / (z * tan_half);
    let ny = dot(rel, up) / (z * tan_half);
    let s = size as f32;
    Some([(0.5 + 0.5 * nx) * s, (0.5 - 0.5 * ny) * s])
}

/// Pick three automatic visible bevel/joint inspection spots for 4x close-up checking.
/// Returns `(spot_name, mesh_point, target_world, cam_world)`.
pub(super) fn auto_bevel_spots(mesh: &Mesh) -> Vec<(&'static str, Vec3, Vec3, Vec3)> {
    let own = mesh.size().map(|v| v.max(1e-4));
    let mid = mesh.middle();
    let z0 = mesh.bounds[0][2];
    let z_shift = 0.5 * own[2] - mid[2];
    let to_world = |p: Vec3| [p[0] - mid[0], p[1] - mid[1], p[2] + z_shift];
    let scale = own[2].max(own[0].max(own[1]) * 1.15) / 1.9878;
    let offset = [1.8287672 * scale, -4.2538716 * scale, 1.033651 * scale];
    let spots = [
        ("foot", [mid[0] + 0.20 * own[0], mid[1] - 0.20 * own[1], z0 + 0.22 * own[2]]),
        ("upper bevel", [mid[0] + 0.25 * own[0], mid[1] - 0.25 * own[1], z0 + 0.72 * own[2]]),
        ("mid bevel", [mid[0] + 0.14 * own[0], mid[1] - 0.30 * own[1], z0 + 0.58 * own[2]]),
    ];
    spots
        .into_iter()
        .map(|(name, p)| {
            let tw = to_world(p);
            let cw = [tw[0] + offset[0], tw[1] + offset[1], tw[2] + offset[2]];
            (name, p, tw, cw)
        })
        .collect()
}

/// True when the caller explicitly asked for CPU-only shading (for headless unit tests).
pub(super) fn use_cpu(words: &Words) -> bool {
    words.has("--cpu") || std::env::var_os("RENDOM_MODEL_CPU").is_some()
}
