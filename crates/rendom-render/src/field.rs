//! Asks the film's distance function on the card, so that a simulation knows its ground and things can be strewn on it.

use crate::error::of_card;
use crate::parts::{Film, card_tick};
use crate::names::{names, names_of};
use crate::shaders::Shaders;
use crate::simple::geometry::upload;
use rendom_core::math::Vec3;
use rendom_core::{Digest, Error, Tick};
use rendom_geometry::with_field;
use std::path::Path;
use std::time::Instant;
use rendom_gpu::{Device, Kernel};
use rendom_look::Numbers;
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

/// The system takes the card away from whoever holds it for two seconds, and what a place costs nobody knows before: in empty
/// air nothing, at a figure that is read out of a table a thousand times as much. So every question begins with a few places
/// from all over its list, and what they took says how many the next submission may hold.
const FIRST: usize = 256;
const MOST: usize = 1 << 17;
/// Seconds one submission should take, and how much longer than the first ones a place may take.
const LONG: f64 = 0.05;
const DOUBT: f64 = 2.0;

/// Asks for all places in portions. `one` takes the numbers of some places and gives their answers.
fn in_portions<A: Clone + Default>(count: usize, mut one: impl FnMut(&[usize]) -> Result<Vec<A>, Error>) -> Result<Vec<A>, Error> {
    let mut all = vec![A::default(); count];
    // the list runs along the surface or the grid: steps of the golden section mix near and far
    let common = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let mut step = ((count as f64 * 0.618) as usize).max(1);
    while common(step, count) != 1 {
        step += 1;
    }
    let (mut done, mut at, mut portion, mut slowest) = (0, 0, FIRST, 0.0f64);
    while done < count {
        let some: Vec<usize> = (0..portion.min(count - done))
            .map(|_| {
                at = (at + step) % count;
                at
            })
            .collect();
        let start = Instant::now();
        for (i, answer) in some.iter().zip(one(&some)?) {
            all[*i] = answer;
        }
        let seconds = start.elapsed().as_secs_f64();
        done += some.len();
        slowest = slowest.max(seconds / some.len() as f64);
        let next = if seconds > LONG { (LONG / slowest / DOUBT) as usize } else { portion * 8 };
        // the way to the card and back is part of the time, so few places look dearer than they are
        portion = next.max(some.len().min(FIRST)).clamp(FIRST / 4, MOST).min(portion * 8);
        if seconds <= LONG {
            slowest = 0.0;
        }
    }
    Ok(all)
}

/// The distance field of a film at one moment.
pub struct Field {
    runner: Runner,
    kernel: Kernel,
    files: Vec<(String, Digest)>,
    numbers: Numbers,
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
        let names = names(film.scene, None, file, film.folder)?;
        let own = rendom_geometry::Field {
            files: vec![("names.slang".into(), names.text)],
            ..rendom_geometry::Field::new(file)
        };
        let source = with_field(shaders.engine("ask_field.slang"), Some(&own)).map_err(of_card)?;
        let kernel = shaders.kernel(&source)?;
        let mut field = Self {
            runner: Runner::new(gpu),
            kernel,
            files: shaders.files(),
            numbers: names.numbers,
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
        self.values = (self.numbers)(&state, None);
        self.tick = card_tick(tick)?;
        self.frame = film.time.rate.tick_to_frame(tick).max(0) as u32;
        Ok(())
    }

    /// The distance at each place, and the number of the object it belongs to.
    pub fn ask(&mut self, places: &[Vec3]) -> Result<Vec<(f32, u32)>, Error> {
        in_portions(places.len(), |some| {
            let mut passes = Passes::new("distances");
            let wide: Vec<[f32; 4]> = some.iter().map(|i| places[*i]).map(|p| [p[0], p[1], p[2], 0.0]).collect();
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
            Ok(found[..some.len()].iter().map(|[bits, object]| (f32::from_bits(*bits), *object)).collect())
        })
    }
}

/// What a film's own surface function says of a place.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Painted {
    /// The colour that light falls on, linear.
    pub colour: Vec3,
    /// 0 mirror, 1 matte.
    pub roughness: f32,
    /// Light it gives off by itself, as a film does that paints its light.
    pub glow: Vec3,
    none: f32,
}

/// `Asked` in `ask_surface.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Asked {
    place: Vec3,
    object: u32,
    normal: Vec3,
    none: u32,
}

/// `Params` in `ask_surface.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct SurfaceParams {
    tick: i32,
    frame: u32,
    count: u32,
    pixel: f32,
}

/// The surface function of a look, asked at places on the film's distance function.
pub struct Paint {
    runner: Runner,
    kernel: Kernel,
    numbers: Numbers,
    values: Vec<f32>,
    object: u32,
}

impl Paint {
    /// Compiles the shader of the look of an object that is a part of `film.distance`. `None` if this look has no shader.
    pub fn new(gpu: &Device, film: Film, object: &rendom_scene::Object) -> Result<Option<Self>, Error> {
        let Some(look) = film.scene.looks.get(&object.look) else {
            return Ok(None);
        };
        let (Some(surface), Some(distance)) = (&look.surface, &film.scene.film.distance) else {
            return Ok(None);
        };
        let mut shaders = Shaders::new(gpu, film.folder);
        let (distance, own) = (shaders.film_file(distance)?, shaders.film_file(surface)?);
        let names = names_of(film.scene, Some(look), &[&distance, &own], film.folder)?;
        let own = rendom_geometry::Field {
            files: vec![("names.slang".into(), names.text)],
            ..rendom_geometry::Field::new(distance)
        };
        let source = with_field(shaders.engine("ask_surface.slang"), Some(&own)).map_err(of_card)?;
        let source = shaders.with_film(source, "film_surface.slang", surface)?;
        let folder = shaders.film_file(surface)?;
        let source = source.include_dir(folder.parent().unwrap_or(film.folder));
        Ok(Some(Self {
            runner: Runner::new(gpu),
            kernel: shaders.kernel(&source)?,
            numbers: names.numbers,
            values: Vec::new(),
            object: object.id().0,
        }))
    }

    /// The surface at each place with its normal, at a moment. Detail finer than `pixel` metres is left out.
    pub fn ask(&mut self, film: Film, tick: Tick, places: &[(Vec3, Vec3)], pixel: f32) -> Result<Vec<Painted>, Error> {
        let scene = Scene { objects: Vec::new(), groups: Vec::new(), ..film.scene.clone() };
        let state = state_at(&scene, &film.time.strikes, tick)?;
        let object = film.scene.objects.iter().find(|object| object.id().0 == self.object);
        self.values = (self.numbers)(&state, object.and_then(|object| film.scene.looks.get(&object.look)));
        in_portions(places.len(), |some| {
            let mut passes = Passes::new("colours");
            let wide: Vec<Asked> = some
                .iter()
                .map(|i| Asked { place: places[*i].0, object: self.object, normal: places[*i].1, none: 0 })
                .collect();
            let from = upload(&mut passes, "asked", &wide);
            let values = upload(&mut passes, "values", &self.values);
            let to = passes.temp_buffer("painted", 32 * some.len() as u64);
            let params = SurfaceParams {
                tick: card_tick(tick)?,
                frame: film.time.rate.tick_to_frame(tick).max(0) as u32,
                count: some.len() as u32,
                pixel,
            };
            let mut pass = passes
                .pass("ask surface", &self.kernel)
                .constants("params", &params)
                .read("asked", from)
                .write("painted", to);
            if self.kernel.layout().param("film_values").is_some() {
                pass = pass.read("film_values", values);
            }
            pass.threads([some.len() as u32, 1, 1]);
            let back = passes.read_back(to);
            let done = self.runner.run(passes).map_err(of_card)?;
            let mut found = done.values::<Painted>(back).map_err(of_card)?;
            found.truncate(some.len());
            Ok(found)
        })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portions_answer_each_place_once_and_stay_short() {
        for count in [0, 1, 2, 255, 256, 257, 100_000] {
            let mut asked = vec![0; count];
            let mut largest = 0;
            let all = in_portions(count, |some| {
                some.iter().for_each(|i| asked[*i] += 1);
                largest = largest.max(some.len());
                // a place at the end of the list takes 20 microseconds, the others nothing
                let dear = some.iter().filter(|i| **i > count / 2).count();
                std::thread::sleep(std::time::Duration::from_micros(20 * dear as u64));
                Ok(some.iter().map(|i| *i as u32 + 1).collect())
            });
            assert!(all.unwrap().iter().enumerate().all(|(i, answer)| *answer == i as u32 + 1));
            assert!(asked.iter().all(|n| *n == 1), "{count}");
            assert!(largest < 60_000, "{largest}");
        }
    }
}
