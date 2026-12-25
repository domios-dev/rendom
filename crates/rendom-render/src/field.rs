//! Asks the film's distance function on the card, so that a simulation knows its ground and things can be strewn on it.

use crate::error::of_card;
use crate::parts::{Film, card_tick};
use crate::names::names;
use crate::shaders::Shaders;
use crate::simple::geometry::upload;
use rendom_core::math::Vec3;
use rendom_core::{Digest, Error, Tick};
use rendom_geometry::with_field;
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
        let mut shaders = Shaders::new(gpu, film.folder);
        let file = film.scene.film.distance.as_deref().unwrap_or_default();
        let path = shaders.film_file(file)?;
        let names = names(film.scene, None, &path, film.folder)?;
        let own = rendom_geometry::Field {
            files: vec![("names.slang".into(), names.text)],
            ..rendom_geometry::Field::new(path)
        };
        let source = with_field(shaders.engine("ask_field.slang"), Some(&own)).map_err(of_card)?;
        let kernel = shaders.kernel(&source)?;
        // the objects are not asked: one of them comes loose at this very moment
        let scene = Scene {
            objects: Vec::new(),
            groups: Vec::new(),
            ..film.scene.clone()
        };
        let state = state_at(&scene, &film.time.strikes, tick)?;
        Ok(Self {
            runner: Runner::new(gpu),
            kernel,
            files: shaders.files(),
            values: (names.numbers)(&state, None),
            tick: card_tick(tick)?,
            frame: film.time.rate.tick_to_frame(tick).max(0) as u32,
        })
    }
}

impl Distances for Field {
    fn at(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error> {
        let mut all = Vec::with_capacity(places.len());
        for some in places.chunks(AT_ONCE) {
            let mut passes = Passes::new("distances");
            let wide: Vec<[f32; 4]> = some.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect();
            let from = upload(&mut passes, "places", &wide);
            let values = upload(&mut passes, "values", &self.values);
            let to = passes.temp_buffer("distances", 4 * some.len() as u64);
            let params = Params {
                tick: self.tick,
                frame: self.frame,
                count: some.len() as u32,
            };
            let mut pass = passes
                .pass("ask field", &self.kernel)
                .constants("params", &params)
                .read("places", from)
                .write("distances", to);
            // a film that asks for no track has no such buffer
            if self.kernel.layout().param("film_values").is_some() {
                pass = pass.read("film_values", values);
            }
            pass.threads([some.len() as u32, 1, 1]);
            let back = passes.read_back(to);
            let done = self.runner.run(passes).map_err(of_card)?;
            let found: Vec<f32> = done.values(back).map_err(of_card)?;
            all.extend(&found[..some.len()]);
        }
        Ok(all)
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
