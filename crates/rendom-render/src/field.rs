//! Asks the film's distance function on the card, so that a simulation knows its ground and things can be strewn on it.

use crate::error::of_card;
use crate::parts::{Film, card_tick};
use crate::shaders::{Shaders, names, values};
use crate::simple::geometry::upload;
use rendom_core::math::Vec3;
use rendom_core::{Digest, Error, Tick};
use rendom_geometry::with_field;
use std::path::Path;
use rendom_gpu::{Device, Kernel};
use rendom_graph::{Graph as Passes, Runner};
use rendom_motion::scatter::Distance;
use rendom_scene::{Scene, state_at};
use rendom_sim::Distances;

/// `Params` in `ask_field.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Params {
    tick: i32,
    frame: u32,
    count: u32,
}

/// Places in one submission: a heavy field takes some milliseconds for them.
const AT_ONCE: usize = 1 << 18;

/// The distance field of a film at one moment.
pub struct Field {
    runner: Runner,
    kernel: Kernel,
    files: Vec<(String, Digest)>,
    values: Vec<f32>,
    tick: i32,
    frame: u32,
}

impl Field {
    /// Compiles the film's file. The scene must name one.
    pub fn new(gpu: &Device, film: Film, tick: Tick) -> Result<Self, Error> {
        let shaders = Shaders::new(gpu, film.folder);
        let file = film.scene.film.distance.as_deref().unwrap_or_default();
        let file = shaders.film_file(file)?;
        Self::of(gpu, shaders, film, &file, tick)
    }

    /// Compiles a file with a `film_distance` that no scene names, such as one written for a single function. `film` gives
    /// the names and tracks it may ask for.
    pub fn of_file(gpu: &Device, film: Film, file: &Path, tick: Tick) -> Result<Self, Error> {
        Self::of(gpu, Shaders::new(gpu, film.folder), film, file, tick)
    }

    fn of(gpu: &Device, mut shaders: Shaders, film: Film, file: &Path, tick: Tick) -> Result<Self, Error> {
        let own = rendom_geometry::Field {
            files: vec![("names.slang".into(), names(film.scene, None)?)],
            ..rendom_geometry::Field::new(file)
        };
        let source = with_field(shaders.engine("ask_field.slang"), Some(&own)).map_err(of_card)?;
        let kernel = shaders.kernel(&source)?;
        let mut field = Self {
            runner: Runner::new(gpu),
            kernel,
            files: shaders.files(),
            values: Vec::new(),
            tick: 0,
            frame: 0,
        };
        field.set_moment(film, tick)?;
        Ok(field)
    }

    /// From now on the function is asked at this moment. Nothing is compiled for it.
    pub fn set_moment(&mut self, film: Film, tick: Tick) -> Result<(), Error> {
        // the objects are not asked: one of them comes loose at this very moment
        let scene = Scene {
            objects: Vec::new(),
            groups: Vec::new(),
            ..film.scene.clone()
        };
        let state = state_at(&scene, &film.time.strikes, tick)?;
        self.values = values(&state, None);
        self.tick = card_tick(tick)?;
        self.frame = film.time.rate.tick_to_frame(tick).max(0) as u32;
        Ok(())
    }

    /// The distance at each place, and the number of the object it belongs to.
    pub fn ask(&mut self, places: &[Vec3]) -> Result<Vec<(f32, u32)>, Error> {
        let mut all = Vec::with_capacity(places.len());
        for some in places.chunks(AT_ONCE) {
            let mut passes = Passes::new("distances");
            let wide: Vec<[f32; 4]> = some.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect();
            let from = upload(&mut passes, "places", &wide);
            let values = upload(&mut passes, "values", &self.values);
            let to = passes.temp_buffer("answers", 8 * some.len() as u64);
            let params = Params {
                tick: self.tick,
                frame: self.frame,
                count: some.len() as u32,
            };
            let mut pass = passes
                .pass("ask field", &self.kernel)
                .constants("params", &params)
                .read("places", from)
                .write("answers", to);
            // a film that asks for no track has no such buffer
            if self.kernel.layout().param("film_values").is_some() {
                pass = pass.read("film_values", values);
            }
            pass.threads([some.len() as u32, 1, 1]);
            let back = passes.read_back(to);
            let done = self.runner.run(passes).map_err(of_card)?;
            let found: Vec<[u32; 2]> = done.values(back).map_err(of_card)?;
            all.extend(found[..some.len()].iter().map(|[bits, object]| (f32::from_bits(*bits), *object)));
        }
        Ok(all)
    }
}

impl Distances for Field {
    fn at(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error> {
        Ok(self.ask(places)?.into_iter().map(|(distance, _)| distance).collect())
    }

    fn files(&self) -> Vec<(String, Digest)> {
        self.files.clone()
    }
}

/// Things are strewn on the same field.
impl Distance for Field {
    fn distances(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error> {
        self.at(places)
    }
}
