//! Asks the film's own distance field at many places, for whoever lays things on it before the film.

use crate::error::of_card;
use crate::parts::card_tick;
use crate::shaders::{Shaders, names, values};
use rendom_core::math::Vec3;
use rendom_core::{Error, Failure, Tick};
use rendom_geometry::{Field, with_field};
use rendom_gpu::{Device, Kernel};
use rendom_graph::{Graph as Passes, Runner};
use rendom_motion::scatter::Distance;
use rendom_scene::{Scene, state_at};
use std::path::Path;
use std::sync::Mutex;

/// Places in one submission: far below what a card may take before the system stops it.
const AT_ONCE: usize = 1 << 20;

/// The film's distance field at one moment.
pub struct Probe {
    kernel: Kernel,
    runner: Mutex<Runner>,
    tick: i32,
    values: Vec<f32>,
}

impl Probe {
    /// Compiles the field of a scene. `folder` holds the scene file.
    pub fn new(gpu: &Device, scene: &Scene, folder: &Path, tick: Tick) -> Result<Self, Error> {
        let mut shaders = Shaders::new(gpu, folder);
        let Some(file) = &scene.film.distance else {
            return Err(Error::new(
                Failure::Refused,
                "scene.no_field",
                "the film has no distance function",
                "name its file under \"film\": {\"distance\": \"field.slang\"}",
            ));
        };
        let field = Field {
            files: vec![("names.slang".into(), names(scene, None)?)],
            ..Field::new(shaders.film_file(file)?)
        };
        let source = with_field(shaders.engine("probe.slang"), Some(&field)).map_err(of_card)?;
        let state = state_at(scene, &Default::default(), tick);
        Ok(Self {
            kernel: shaders.kernel(&source)?,
            runner: Mutex::new(Runner::new(gpu)),
            tick: card_tick(tick)?,
            // a track that hangs on a strike has no value yet; then all of them count as 0
            values: state.map_or_else(
                |_| vec![0.0; scene.tracks.len().max(1)],
                |state| values(&state, None),
            ),
        })
    }
}

impl Distance for Probe {
    fn distances(&self, places: &[Vec3]) -> Result<Vec<f32>, Error> {
        let mut runner = self
            .runner
            .lock()
            .unwrap_or_else(|broken| broken.into_inner());
        let mut all = Vec::with_capacity(places.len());
        for places in places.chunks(AT_ONCE) {
            let mut passes = Passes::new("ask the field");
            let count = places.len() as u32;
            let from = passes.temp_buffer("places", 12 * u64::from(count));
            passes.upload(from, places);
            let tracks = passes.temp_buffer("values", 4 * self.values.len() as u64);
            passes.upload(tracks, &self.values);
            let to = passes.temp_buffer("distances", 4 * u64::from(count));
            let mut pass = passes
                .pass("probe", &self.kernel)
                .constants("params", &[count, self.tick as u32])
                .read("places", from)
                .write("distances", to);
            if self.kernel.layout().param("film_values").is_some() {
                pass = pass.read("film_values", tracks);
            }
            pass.threads([count, 1, 1]);
            let back = passes.read_back(to);
            let done: Vec<f32> = runner
                .run(passes)
                .and_then(|done| done.values(back))
                .map_err(of_card)?;
            all.extend_from_slice(&done[..places.len()]);
        }
        Ok(all)
    }
}
