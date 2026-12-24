//! Camera rays, plain materials, the film's own surfaces, and one light.

use super::geometry::upload;
use crate::error::refused;
use crate::parts::{self, Film, FilmMoment, Moment, Seen};
use crate::shaders::{Shaders, names, values};
use rendom_core::math::{Vec3, normalize};
use rendom_core::{Error, Name, Ray};
use rendom_gpu::Kernel;
use rendom_graph::{BufferId, Graph as Passes};
use rendom_scene::Scene;
use rendom_shader::ParamKind;

/// `Material` in `surface.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Material {
    colour: Vec3,
    object: u32,
    roughness: f32,
    metal: f32,
}

/// `Light` in `film.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Light {
    way: Vec3,
    index: u32,
    colour: Vec3,
}

/// `Params` in `camera.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct CameraParams {
    pos: Vec3,
    radius: f32,
    right: Vec3,
    focus: f32,
    up: Vec3,
    frame: u32,
    middle: Vec3,
    sample: u32,
    size: [u32; 2],
    seed: [u32; 2],
}

/// `Params` in `surface_film.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct FilmParams {
    moment: FilmMoment,
    pixels: u32,
    objects: u32,
    pixel_size: f32,
}

/// `Params` in `light.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct LightParams {
    light: Light,
    moment: FilmMoment,
    pixels: u32,
    pixel_size: f32,
}

/// A look with its own shader: its pass and the objects that wear it.
struct Own {
    pass: String,
    look: Name,
    kernel: Kernel,
    objects: Vec<u32>,
}

/// The simple look.
pub struct Look {
    camera: Kernel,
    surface: Kernel,
    /// Bytes of a `Surface`.
    stride: u32,
    materials: Vec<Material>,
    own: Vec<Own>,
    ask: Kernel,
    light: Kernel,
    key: Light,
}

impl Look {
    /// Compiles the passes; each look of the film with its own shader is one.
    pub fn new(shaders: &mut Shaders, film: Film) -> Result<Self, Error> {
        let scene = film.scene;
        let key = key_light(scene)?;
        let materials = materials(scene)?;
        let surface = shaders.kernel(&shaders.engine("surface.slang"))?;
        let stride = match surface.layout().param("surfaces").map(|p| p.kind) {
            Some(ParamKind::Buffer { stride, .. }) => stride,
            _ => unreachable!("surface.slang writes surfaces"),
        };
        let mut own = Vec::new();
        for (name, look) in &scene.looks {
            let Some(file) = &look.surface else { continue };
            let source = shaders.engine("surface_film.slang");
            let source = shaders
                .with_film(source, "film_surface.slang", file)?
                .with_file("names.slang", names(scene, Some(look))?);
            let wearing = scene.objects.iter().filter(|object| object.look == *name);
            let objects: Vec<u32> = wearing.map(|object| object.id().0).collect();
            // Compiled even if nobody wears it, so that a mistake in it is found.
            let kernel = shaders.kernel(&source)?;
            if !objects.is_empty() {
                own.push(Own {
                    pass: format!("surface.{name}"),
                    look: name.clone(),
                    kernel,
                    objects,
                });
            }
        }
        let ask = shaders.engine("light.slang").define("ASK", 1).entry("ask");
        let light = shaders.engine("light.slang").define("ASK", 0);
        let light = match &scene.film.light {
            None => light.define("FILM_LIGHT", 0),
            Some(file) => shaders
                .with_film(light.define("FILM_LIGHT", 1), "film_light.slang", file)?
                .with_file("names.slang", names(scene, None)?),
        };
        Ok(Self {
            camera: shaders.kernel(&shaders.engine("camera.slang"))?,
            surface,
            stride,
            materials,
            own,
            ask: shaders.kernel(&ask)?,
            light: shaders.kernel(&light)?,
            key,
        })
    }

    fn light_params(&self, moment: &Moment) -> LightParams {
        LightParams {
            light: self.key,
            moment: moment.for_film(),
            pixels: moment.pixels(),
            pixel_size: moment.pixel_size(),
        }
    }
}

/// The values of a look by name, as many numbers as wanted.
fn numbers<const N: usize>(
    look: (&Name, &rendom_scene::Look),
    name: &str,
    without: Option<[f32; N]>,
) -> Result<[f32; N], Error> {
    let found = look.1.values.iter().find(|(key, _)| key.as_str() == name);
    let given = found.and_then(|(_, values)| <[f32; N]>::try_from(values.as_slice()).ok());
    match (found, given, without) {
        (_, Some(values), _) if values.iter().all(|x| x.is_finite()) => Ok(values),
        (None, _, Some(values)) => Ok(values),
        _ => Err(refused(
            "render.look_value",
            format!("look \"{}\" needs \"{name}\" as {N} numbers", look.0),
            "write it under \"values\" of the look",
        )),
    }
}

fn unknown_values(look: (&Name, &rendom_scene::Look), known: &[&str]) -> Result<(), Error> {
    let mut names = look.1.values.keys();
    match names.find(|name| !known.contains(&name.as_str())) {
        None => Ok(()),
        Some(name) => Err(refused(
            "render.look_value",
            format!(
                "look \"{}\" has no value \"{name}\"; known: {}",
                look.0,
                known.join(", ")
            ),
            "correct or remove the value",
        )),
    }
}

/// The one light. Other kinds than materials and one light are refused, not left out.
fn key_light(scene: &Scene) -> Result<Light, Error> {
    let mut key = None;
    for look in &scene.looks {
        let kind = look.1.kind.as_str();
        match kind {
            "light.key" if key.is_none() => {
                unknown_values(look, &["direction", "colour"])?;
                let way: Vec3 = numbers(look, "direction", None)?;
                if way == [0.0; 3] {
                    return Err(refused(
                        "render.look_value",
                        format!("the direction of \"{}\" is zero", look.0),
                        "write the way to the light, such as [-0.5, -0.6, 0.62]",
                    ));
                }
                key = Some(Light {
                    way: normalize(way),
                    index: 0,
                    colour: numbers(look, "colour", None)?,
                });
            }
            "material.plain" | "material.film" => {}
            _ => {
                return Err(refused(
                    "render.look_kind",
                    format!(
                        "look \"{}\" is a second light or of a kind that cannot be drawn yet: {kind}",
                        look.0
                    ),
                    "the simple passes know material.plain, material.film and one light.key",
                ));
            }
        }
    }
    key.ok_or_else(|| {
        refused(
            "render.no_light",
            "the scene has no light",
            "add a look of the kind light.key with direction and colour",
        )
    })
}

/// The material of each object without a shader of its own.
fn materials(scene: &Scene) -> Result<Vec<Material>, Error> {
    let mut all = Vec::new();
    for object in &scene.objects {
        // `Scene::check` has made sure that the look is there.
        let look = (&object.look, &scene.looks[&object.look]);
        if look.1.surface.is_some() {
            continue;
        }
        if look.1.kind.as_str() != "material.plain" {
            return Err(refused(
                "render.look_kind",
                format!(
                    "\"{}\" wears \"{}\", which is no material by itself",
                    object.name, look.0
                ),
                "give the look the kind material.plain, or a \"surface\" file",
            ));
        }
        unknown_values(look, &["colour", "roughness", "metal"])?;
        all.push(Material {
            colour: numbers(look, "colour", Some([0.5; 3]))?,
            object: object.id().0,
            roughness: numbers(look, "roughness", Some([0.8]))?[0],
            metal: numbers(look, "metal", Some([0.0]))?[0],
        });
    }
    Ok(all)
}

impl parts::Look for Look {
    fn camera(&self, passes: &mut Passes, moment: &Moment) -> BufferId {
        let camera = moment.camera();
        let [width, height] = moment.size;
        let [right, middle, up] = camera.frame(width as f32 / height as f32);
        let seed = moment.film.scene.seed;
        let params = CameraParams {
            pos: camera.pos,
            radius: 0.5 * camera.aperture,
            right,
            focus: camera.focus,
            up,
            frame: moment.frame,
            middle,
            sample: moment.sample,
            size: moment.size,
            seed: [seed as u32, (seed >> 32) as u32],
        };
        let size = size_of::<Ray>() as u64 * u64::from(moment.pixels());
        let rays = passes.temp_buffer("rays", size);
        passes
            .pass("camera", &self.camera)
            .constants("params", &params)
            .write("rays", rays)
            .threads([width, height, 1]);
        rays
    }

    fn surfaces(
        &self,
        passes: &mut Passes,
        rays: BufferId,
        hits: BufferId,
        moment: &Moment,
    ) -> BufferId {
        let pixels = moment.pixels();
        let size = u64::from(self.stride) * u64::from(pixels);
        let surfaces = passes.temp_buffer("surfaces", size);
        let count = self.materials.len() as u32;
        let mut materials = self.materials.clone();
        materials.resize(materials.len().max(1), bytemuck::Zeroable::zeroed());
        let materials = upload(passes, "materials", &materials);
        passes
            .pass("surface", &self.surface)
            .constants("params", &[pixels, count])
            .read("materials", materials)
            .read("hits", hits)
            .write("surfaces", surfaces)
            .threads([pixels, 1, 1]);
        for own in &self.own {
            let objects = upload(passes, "objects", &own.objects);
            let look = &moment.film.scene.looks[&own.look];
            let numbers = upload(passes, "values", &values(moment.state, Some(look)));
            let params = FilmParams {
                moment: moment.for_film(),
                pixels,
                objects: own.objects.len() as u32,
                pixel_size: moment.pixel_size(),
            };
            let pass = passes
                .pass(&own.pass, &own.kernel)
                .constants("params", &params)
                .read("objects", objects)
                .read("hits", hits)
                .read("rays", rays)
                .update("surfaces", surfaces);
            let pass = if own.kernel.layout().param("film_values").is_some() {
                pass.read("film_values", numbers)
            } else {
                pass
            };
            pass.threads([pixels, 1, 1]);
        }
        surfaces
    }

    fn ask(
        &self,
        passes: &mut Passes,
        rays: BufferId,
        hits: BufferId,
        moment: &Moment,
    ) -> (BufferId, u32) {
        let pixels = moment.pixels();
        let asked = passes.temp_buffer("asked", size_of::<Ray>() as u64 * u64::from(pixels));
        passes
            .pass("ask", &self.ask)
            .constants("params", &self.light_params(moment))
            .read("hits", hits)
            .read("rays", rays)
            .write("asked", asked)
            .threads([pixels, 1, 1]);
        (asked, pixels)
    }

    fn light(&self, passes: &mut Passes, seen: Seen, free: BufferId, moment: &Moment) -> BufferId {
        let pixels = moment.pixels();
        let light = passes.temp_buffer("light", 12 * u64::from(pixels));
        let numbers = upload(passes, "values", &values(moment.state, None));
        let pass = passes
            .pass("light", &self.light)
            .constants("params", &self.light_params(moment))
            .read("hits", seen.hits)
            .read("rays", seen.rays)
            .read("surfaces", seen.surfaces)
            .read("free", free)
            .write("light", light);
        let pass = if self.light.layout().param("film_values").is_some() {
            pass.read("film_values", numbers)
        } else {
            pass
        };
        pass.threads([pixels, 1, 1]);
        light
    }
}
