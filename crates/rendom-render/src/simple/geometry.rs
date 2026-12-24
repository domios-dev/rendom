//! Hits and shadows: one ray structure rebuilt for each sample, planes by formula, the field by
//! walking through it.

use crate::error::of_card;
use crate::parts::{self, Film, FilmMoment, Moment, Pieces, World};
use crate::shaders::{Shaders, names, values};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Error, Hit};
use rendom_gpu::{Accel, Instance, Kernel};
use rendom_graph::{AccelId, BufferId, Graph as Passes, PassBuilder};
use rendom_scene::Build;

/// `Space` in `world.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Space {
    middle: Vec3,
    object: u32,
    turn: Turn,
    size: Vec3,
    kind: u32,
}

/// `World` in `world.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Constants {
    moment: FilmMoment,
    rays: u32,
    spaces: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Place {
    shape: u64,
    count: u32,
    unused: u32,
}

/// What [`parts::Geometry::build`] leaves for the rays of the same sample.
#[derive(Clone, Copy)]
struct Built {
    pieces: Pieces,
    scene: AccelId,
    spaces: BufferId,
    values: BufferId,
    count: u32,
}

/// The simple geometry.
pub struct Geometry {
    place: Kernel,
    trace: Kernel,
    shadow: Kernel,
    shape: Accel,
    scene: Accel,
    built: Option<Built>,
}

impl Geometry {
    /// Compiles the passes, the film's distance function in two of them.
    pub fn new(shaders: &mut Shaders, world: &World, film: Film) -> Result<Self, Error> {
        let mut with_field = |file: &str| {
            let source = shaders.engine(file);
            let source = match &film.scene.film.distance {
                None => source.define("FIELD", 0),
                Some(own) => shaders
                    .with_film(source.define("FIELD", 1), "film_distance.slang", own)?
                    .with_file("names.slang", names(film.scene, None)?),
            };
            shaders.kernel(&source)
        };
        let (trace, shadow) = (with_field("trace.slang")?, with_field("shadow.slang")?);
        let place = shaders.kernel(&shaders.engine("place.slang"))?;
        let gpu = shaders.gpu();
        let shape = gpu.unit_box().map_err(of_card)?;
        let scene = gpu
            .scene_accel("pieces", world.rows, std::slice::from_ref(&shape))
            .map_err(of_card)?;
        Ok(Self {
            place,
            trace,
            shadow,
            shape,
            scene,
            built: None,
        })
    }

    fn built(&self) -> &Built {
        self.built.as_ref().expect("build comes before the rays")
    }

    /// What both ray passes read.
    fn rays<'p>(
        &self,
        passes: &'p mut Passes,
        name: &str,
        kernel: &Kernel,
        (rays, count): (BufferId, u32),
        moment: &Moment,
    ) -> PassBuilder<'p> {
        let built = self.built();
        let constants = Constants {
            moment: moment.for_film(),
            rays: count,
            spaces: built.count,
        };
        let pass = passes
            .pass(name, kernel)
            .constants("world", &constants)
            .read("scene", built.scene)
            .read("spaces", built.spaces)
            .read("rays", rays);
        // There only if the film's function asks for names.
        if kernel.layout().param("film_values").is_some() {
            pass.read("film_values", built.values)
        } else {
            pass
        }
    }
}

impl parts::Geometry for Geometry {
    fn build(&mut self, passes: &mut Passes, pieces: Pieces, moment: &Moment) -> Result<(), Error> {
        let size = size_of::<Instance>() as u64 * u64::from(pieces.rows);
        let instances = passes.temp_buffer("instances", size);
        let place = Place {
            shape: self.shape.address(),
            count: pieces.rows,
            unused: 0,
        };
        passes
            .pass("place", &self.place)
            .constants("params", &place)
            .read("rest", pieces.rest)
            .read("now", pieces.now)
            .write("instances", instances)
            .threads([pieces.rows, 1, 1]);
        let scene = passes.accel(&self.scene);
        passes.build_scene("build", scene, instances, pieces.rows);

        let objects = moment.film.scene.objects.iter().zip(&moment.state.objects);
        let mut spaces: Vec<Space> = objects
            .filter_map(|(object, state)| {
                let kind = match object.build {
                    Build::Plane => 0,
                    Build::Field => 1,
                    _ => return None,
                };
                Some(state.space().map(|space| Space {
                    middle: space.middle,
                    object: state.id.0,
                    turn: space.turn,
                    size: space.size,
                    kind,
                }))
            })
            .collect::<Result<_, Error>>()?;
        let count = spaces.len() as u32;
        spaces.resize(spaces.len().max(1), bytemuck::Zeroable::zeroed());
        self.built = Some(Built {
            pieces,
            scene,
            spaces: upload(passes, "spaces", &spaces),
            values: upload(passes, "values", &values(moment.state, None)),
            count,
        });
        Ok(())
    }

    fn trace(&self, passes: &mut Passes, rays: BufferId, count: u32, moment: &Moment) -> BufferId {
        let hits = passes.temp_buffer("hits", size_of::<Hit>() as u64 * u64::from(count));
        let pieces = self.built().pieces;
        self.rays(passes, "trace", &self.trace, (rays, count), moment)
            .read("rest", pieces.rest)
            .read("now", pieces.now)
            .write("hits", hits)
            .threads([count, 1, 1]);
        hits
    }

    fn shadow(&self, passes: &mut Passes, rays: BufferId, count: u32, moment: &Moment) -> BufferId {
        let free = passes.temp_buffer("free", 4 * u64::from(count));
        self.rays(passes, "shadow", &self.shadow, (rays, count), moment)
            .write("free", free)
            .threads([count, 1, 1]);
        free
    }
}

/// A small table that is new in each sample.
pub(super) fn upload<T: bytemuck::NoUninit>(
    passes: &mut Passes,
    name: &str,
    data: &[T],
) -> BufferId {
    let buffer = passes.temp_buffer(name, size_of_val(data) as u64);
    passes.upload(buffer, data);
    buffer
}
