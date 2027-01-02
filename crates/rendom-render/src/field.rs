//! Asks the film's distance function on the card, so that a simulation knows its ground and things can be strewn on it.

use crate::error::of_card;
use crate::parts::{Film, card_tick};
use crate::names::{names, names_of};
use crate::shaders::Shaders;
use crate::simple::geometry::upload;
use rendom_core::math::Vec3;
use rendom_core::{Digest, Error, Tick};
use rendom_geometry::with_field;
use rayon::prelude::*;
use std::ops::Range;
use std::path::Path;
use std::time::Instant;
use rendom_gpu::{Device, Kernel};
use rendom_look::Numbers;
use rendom_graph::{Graph as Passes, Runner};
use rendom_motion::scatter::Distance;
use rendom_scene::Scene;
use rendom_sim::Distances;

/// `Params` in `ask_field.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Params {
    tick: i32,
    frame: u32,
    count: u32,
    first: u32,
}

/// The system takes the card away from whoever holds it for two seconds, and what a place costs nobody knows before: in empty
/// air nothing, at a figure that is read out of a table a thousand times as much. So the first question of a moment begins
/// with one place, then takes a few from all over its list, and what they took says how many the next submission may hold.
const GROWTH: usize = 8;
const MOST: usize = 1 << 21;
/// Seconds one submission should take. The places of a list are mixed, so a fifth of a second is four times out of reach.
const LONG: f64 = 0.05;

/// What the questions have cost so far.
#[derive(Debug, Clone, Copy, Default)]
pub struct Cost {
    /// Submissions to the card, and places in them.
    pub submissions: u64,
    pub places: u64,
    /// Seconds on this machine's clock, with the way there and back and all waiting for others.
    pub seconds: f64,
    /// Seconds the card worked, and at the longest submission.
    pub card: f64,
    pub longest: f64,
    /// Places the next question may begin with, from what the last ones took.
    first: usize,
}

/// A question begins with no more than this.
const FIRST: usize = 1 << 18;

/// Asks for all places in portions. `one` takes some of the places, as ranges of their numbers, and gives their answers, and
/// the seconds the card worked for them: on the clock of this machine also the others who use the card would count.
fn in_portions<A: Copy + Default>(
    count: usize,
    cost: &mut Cost,
    mut one: impl FnMut(&[Range<usize>]) -> Result<(Vec<A>, f64), Error>,
) -> Result<Vec<A>, Error> {
    let mut all = Vec::new();
    // the list runs along the surface or the grid: steps of the golden section mix near and far
    let common = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    // neighbours go together where the list is long, which is kinder to the memory
    let run = if count < 1 << 15 { 1 } else { 64 };
    let runs = count.div_ceil(run);
    let mut step = ((runs as f64 * 0.618) as usize).max(1);
    while common(step, runs) != 1 {
        step += 1;
    }
    let (mut done, mut at, mut portion) = (0, 0, cost.first.max(1));
    while done < count {
        let start = Instant::now();
        let whole = done == 0 && portion >= count;
        let mut some = Vec::new();
        let mut held = 0;
        if whole {
            some.push(0..count);
            held = count;
        }
        while held < portion && done + held < count {
            at = (at + step) % runs;
            some.push(at * run..((at + 1) * run).min(count));
            held += some[some.len() - 1].len();
        }
        let (answers, seconds) = one(&some)?;
        if whole {
            all = answers;
        } else {
            all.resize(count, A::default());
            let mut rest = &answers[..];
            for range in &some {
                let (own, left) = rest.split_at(range.len());
                all[range.clone()].copy_from_slice(own);
                rest = left;
            }
        }
        done += held;
        cost.submissions += 1;
        cost.places += held as u64;
        cost.seconds += start.elapsed().as_secs_f64();
        cost.card += seconds;
        cost.longest = cost.longest.max(seconds);
        let fits = (held as f64 * LONG / seconds.max(1e-6)) as usize;
        portion = fits.min(held * GROWTH).clamp(1, MOST);
        cost.first = if seconds > LONG { cost.first / 2 } else { cost.first.max(held).min(FIRST) };
    }
    Ok(all)
}

/// The distance field of a film at one moment.
pub struct Field {
    runner: Runner,
    kernel: Kernel,
    pattern: Option<Kernel>,
    files: Vec<(String, Digest)>,
    numbers: Numbers,
    moment: Moment,
    /// The ticks that were asked.
    known: Vec<i32>,
    /// Of all questions so far.
    pub cost: Cost,
}

/// When a field is asked: all that changes in it with the time.
#[derive(Debug, Clone, Default)]
pub struct Moment {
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
        Self::of(gpu, shaders, film, &file, tick, false)
    }

    /// Compiles the film's file together with `ask_pattern.slang` so [`Field::pattern_at`] may be asked (`--pattern`).
    pub fn new_with_pattern(gpu: &Device, film: Film, tick: Tick) -> Result<Self, Error> {
        let shaders = Shaders::new(gpu, film.folder);
        let file = film.scene.film.distance.as_deref().unwrap_or_default();
        let file = shaders.film_file(file)?;
        Self::of(gpu, shaders, film, &file, tick, true)
    }

    /// Compiles a file with a `film_distance` that no scene names, such as one written for a single function. `film` gives
    /// the names and tracks it may ask for.
    pub fn of_file(gpu: &Device, film: Film, file: &Path, tick: Tick) -> Result<Self, Error> {
        Self::of(gpu, Shaders::new(gpu, film.folder), film, file, tick, false)
    }

    fn of(gpu: &Device, mut shaders: Shaders, film: Film, file: &Path, tick: Tick, want_pattern: bool) -> Result<Self, Error> {
        let names = names(film.scene, None, file, film.folder)?;
        let own = rendom_geometry::Field {
            files: vec![("names.slang".into(), names.text.to_string())],
            ..rendom_geometry::Field::new(file)
        };
        let source = with_field(shaders.engine("ask_field.slang"), Some(&own)).map_err(of_card)?;
        let kernel = shaders.kernel(&source)?;
        let pattern = if want_pattern {
            let pat_source = with_field(shaders.engine("ask_pattern.slang"), Some(&own)).map_err(of_card)?;
            Some(shaders.kernel(&pat_source)?)
        } else {
            None
        };
        let mut field = Self {
            runner: Runner::new(gpu),
            kernel,
            pattern,
            files: shaders.files(),
            numbers: names.numbers,
            moment: Moment::default(),
            known: Vec::new(),
            cost: Cost::default(),
        };
        field.moment = field.moment_at(film, tick)?;
        Ok(field)
    }

    /// The film at this tick, to ask about. Nothing is compiled for it.
    pub fn moment_at(&self, film: Film, tick: Tick) -> Result<Moment, Error> {
        // the objects are not asked: one of them comes loose at this very moment
        let scene = Scene {
            objects: Vec::new(),
            groups: Vec::new(),
            ..film.scene.clone()
        };
        let state = (Film { scene: &scene, ..film }).state_at(tick)?;
        Ok(Moment {
            values: (self.numbers)(&state, None),
            tick: card_tick(tick)?,
            frame: film.time.rate.tick_to_frame(tick).max(0) as u32,
        })
    }

    /// The distance at each place, and the number of the object it belongs to.
    pub fn ask(&mut self, places: &[Vec3]) -> Result<Vec<(f32, u32)>, Error> {
        let moment = self.moment.clone();
        Ok(self.ask_at(&[(&moment, places)], |distance, object| (distance, object))?.remove(0))
    }

    /// The same for places at several moments, all in the same submissions. `say` makes an answer of the distance and the
    /// number of the object.
    pub fn ask_at<T: Send>(
        &mut self,
        questions: &[(&Moment, &[Vec3])],
        say: impl Fn(f32, u32) -> T + Sync,
    ) -> Result<Vec<Vec<T>>, Error> {
        for (moment, _) in questions {
            if !self.known.contains(&moment.tick) {
                self.known.push(moment.tick);
                // Once calibrated on the first moment, keep a safe moderate starting portion instead
                // of ramping up from 1 point per new moment (saves ~7 serial submissions per moment).
                self.cost.first = if self.cost.first == 0 {
                    1
                } else {
                    self.cost.first.clamp(64, 8192)
                };
            }
        }
        let mut starts = vec![0];
        for (_, places) in questions {
            starts.push(starts[starts.len() - 1] + places.len());
        }
        let count = starts[questions.len()];
        let all = in_portions(count, &mut self.cost, |some| {
            // which question, where in its places, and where in this portion; those of one question together
            let mut parts: Vec<(usize, Range<usize>, usize)> = Vec::new();
            let mut held = 0;
            for range in some {
                let mut from = range.start;
                while from < range.end {
                    let q = starts.partition_point(|start| *start <= from) - 1;
                    let to = range.end.min(starts[q + 1]);
                    parts.push((q, from - starts[q]..to - starts[q], held));
                    held += to - from;
                    from = to;
                }
            }
            let in_order = parts.is_sorted_by_key(|part| part.0);
            if !in_order {
                parts.sort_by_key(|part| part.0);
            }
            let mut wide = vec![[0.0f32; 4]; held];
            let mut rest = &mut wide[..];
            let mut pieces = Vec::new();
            for (q, range, _) in &parts {
                for places in questions[*q].1[range.clone()].chunks(1 << 14) {
                    let (own, left) = rest.split_at_mut(places.len());
                    pieces.push((own, places));
                    rest = left;
                }
            }
            pieces.into_par_iter().with_min_len(32).for_each(|(own, places)| {
                own.iter_mut().zip(places).for_each(|(wide, [x, y, z])| *wide = [*x, *y, *z, 0.0]);
            });

            let mut passes = Passes::new("distances");
            let from = upload(&mut passes, "places", &wide);
            let to = passes.temp_buffer("answers", 8 * held as u64);
            let mut first = 0;
            for of in parts.chunk_by(|a, b| a.0 == b.0) {
                let moment = questions[of[0].0].0;
                let count = of.iter().map(|part| part.1.len()).sum::<usize>() as u32;
                let params = Params { tick: moment.tick, frame: moment.frame, count, first };
                let values = upload(&mut passes, "values", &moment.values);
                let mut pass = passes.pass("ask field", &self.kernel).constants("params", &params).read("places", from);
                // each moment writes its part only: what the ones before it wrote has to stay
                pass = if first == 0 { pass.write("answers", to) } else { pass.update("answers", to) };
                // a film that asks for no track has no such buffer
                if self.kernel.layout().param("film_values").is_some() {
                    pass = pass.read("film_values", values);
                }
                pass.threads([count, 1, 1]);
                first += count;
            }
            let back = passes.read_back(to);
            let done = self.runner.run(passes).map_err(of_card)?;
            let mut found: Vec<[u32; 2]> = done.values(back).map_err(of_card)?;
            found.truncate(held);
            if !in_order {
                let mut sorted = vec![[0; 2]; held];
                let mut rest = &found[..];
                for (_, range, at) in &parts {
                    let (own, left) = rest.split_at(range.len());
                    sorted[*at..at + range.len()].copy_from_slice(own);
                    rest = left;
                }
                found = sorted;
            }
            Ok((found, 1e-3 * done.report.gpu_ms))
        })?;
        let own = starts.par_windows(2).map(|ends| {
            let own = &all[ends[0]..ends[1]];
            own.iter().map(|[bits, object]| say(f32::from_bits(*bits), *object)).collect()
        });
        Ok(own.collect())
    }

    /// `pattern_point` from `film_distance` at each place of `moment`. Only when opened with [`Field::new_with_pattern`].
    pub fn pattern_at(&mut self, moment: &Moment, places: &[Vec3]) -> Result<Vec<Vec3>, Error> {
        Ok(self.pattern_at_many(&[(moment, places)])?.remove(0))
    }

    /// Batched `pattern_point` lookup across several moments in shared GPU submissions.
    pub fn pattern_at_many(&mut self, questions: &[(&Moment, &[Vec3])]) -> Result<Vec<Vec<Vec3>>, Error> {
        let kernel = self.pattern.as_ref().expect("Field was opened with new_with_pattern").clone();
        for (moment, _) in questions {
            if !self.known.contains(&moment.tick) {
                self.known.push(moment.tick);
                self.cost.first = if self.cost.first == 0 {
                    1
                } else {
                    self.cost.first.clamp(64, 8192)
                };
            }
        }
        let mut starts = vec![0];
        for (_, places) in questions {
            starts.push(starts[starts.len() - 1] + places.len());
        }
        let count = starts[questions.len()];
        let all = in_portions(count, &mut self.cost, |some| {
            let mut parts: Vec<(usize, Range<usize>, usize)> = Vec::new();
            let mut held = 0;
            for range in some {
                let mut from = range.start;
                while from < range.end {
                    let q = starts.partition_point(|start| *start <= from) - 1;
                    let to = range.end.min(starts[q + 1]);
                    parts.push((q, from - starts[q]..to - starts[q], held));
                    held += to - from;
                    from = to;
                }
            }
            let in_order = parts.is_sorted_by_key(|part| part.0);
            if !in_order {
                parts.sort_by_key(|part| part.0);
            }
            let mut wide = vec![[0.0f32; 4]; held];
            let mut rest = &mut wide[..];
            let mut pieces = Vec::new();
            for (q, range, _) in &parts {
                for places in questions[*q].1[range.clone()].chunks(1 << 14) {
                    let (own, left) = rest.split_at_mut(places.len());
                    pieces.push((own, places));
                    rest = left;
                }
            }
            pieces.into_par_iter().with_min_len(32).for_each(|(own, places)| {
                own.iter_mut().zip(places).for_each(|(wide, [x, y, z])| *wide = [*x, *y, *z, 0.0]);
            });

            let mut passes = Passes::new("patterns");
            let from = upload(&mut passes, "places", &wide);
            let to = passes.temp_buffer("answers", 16 * held as u64);
            let mut first = 0;
            for of in parts.chunk_by(|a, b| a.0 == b.0) {
                let moment = questions[of[0].0].0;
                let count = of.iter().map(|part| part.1.len()).sum::<usize>() as u32;
                let params = Params { tick: moment.tick, frame: moment.frame, count, first };
                let values = upload(&mut passes, "values", &moment.values);
                let mut pass = passes
                    .pass("ask pattern", &kernel)
                    .constants("params", &params)
                    .read("places", from);
                pass = if first == 0 { pass.write("answers", to) } else { pass.update("answers", to) };
                if kernel.layout().param("film_values").is_some() {
                    pass = pass.read("film_values", values);
                }
                pass.threads([count, 1, 1]);
                first += count;
            }
            let back = passes.read_back(to);
            let done = self.runner.run(passes).map_err(of_card)?;
            let mut found: Vec<[f32; 4]> = done.values(back).map_err(of_card)?;
            found.truncate(held);
            if !in_order {
                let mut sorted = vec![[0.0f32; 4]; held];
                let mut rest = &found[..];
                for (_, range, at) in &parts {
                    let (own, left) = rest.split_at(range.len());
                    sorted[*at..at + range.len()].copy_from_slice(own);
                    rest = left;
                }
                found = sorted;
            }
            Ok((found, 1e-3 * done.report.gpu_ms))
        })?;
        let own = starts.par_windows(2).map(|ends| {
            all[ends[0]..ends[1]]
                .iter()
                .map(|&[x, y, z, _]| [x, y, z].map(|v| if v.is_finite() { v } else { 0.0 }))
                .collect()
        });
        Ok(own.collect())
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
    /// Of all questions so far.
    pub cost: Cost,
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
            files: vec![("names.slang".into(), names.text.to_string())],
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
            cost: Cost::default(),
        }))
    }

    /// The surface at each place with its normal, at a moment. Detail finer than `pixel` metres is left out.
    pub fn ask(&mut self, film: Film, tick: Tick, places: &[(Vec3, Vec3)], pixel: f32) -> Result<Vec<Painted>, Error> {
        let scene = Scene { objects: Vec::new(), groups: Vec::new(), ..film.scene.clone() };
        let state = (Film { scene: &scene, ..film }).state_at(tick)?;
        let object = film.scene.objects.iter().find(|object| object.id().0 == self.object);
        self.values = (self.numbers)(&state, object.and_then(|object| film.scene.looks.get(&object.look)));
        in_portions(places.len(), &mut self.cost, |some| {
            let mut passes = Passes::new("colours");
            let wide: Vec<Asked> = some
                .iter()
                .flat_map(|range| range.clone())
                .map(|i| Asked { place: places[i].0, object: self.object, normal: places[i].1, none: 0 })
                .collect();
            let from = upload(&mut passes, "asked", &wide);
            let values = upload(&mut passes, "values", &self.values);
            let to = passes.temp_buffer("painted", 32 * wide.len() as u64);
            let params = SurfaceParams {
                tick: card_tick(tick)?,
                frame: film.time.rate.tick_to_frame(tick).max(0) as u32,
                count: wide.len() as u32,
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
            pass.threads([wide.len() as u32, 1, 1]);
            let back = passes.read_back(to);
            let done = self.runner.run(passes).map_err(of_card)?;
            let mut found = done.values::<Painted>(back).map_err(of_card)?;
            found.truncate(wide.len());
            Ok((found, 1e-3 * done.report.gpu_ms))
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
            let all = in_portions(count, &mut Cost::default(), |some| {
                let some: Vec<usize> = some.iter().flat_map(|range| range.clone()).collect();
                some.iter().for_each(|i| asked[*i] += 1);
                largest = largest.max(some.len());
                // a place at the end of the list takes 20 microseconds, the others nothing
                let dear = some.iter().filter(|i| **i > count / 2).count();
                Ok((some.iter().map(|i| *i as u32 + 1).collect(), 20e-6 * dear as f64))
            });
            assert!(all.unwrap().iter().enumerate().all(|(i, answer)| *answer == i as u32 + 1));
            assert!(asked.iter().all(|n| *n == 1), "{count}");
            assert!(largest < 60_000, "{largest}");
        }
    }

    #[test]
    fn a_dear_function_is_asked_in_short_portions_from_the_beginning() {
        let mut largest = 0;
        let all = in_portions(60, &mut Cost::default(), |some| {
            let some: Vec<usize> = some.iter().flat_map(|range| range.clone()).collect();
            largest = largest.max(some.len());
            Ok((vec![1u32; some.len()], 0.01 * some.len() as f64))
        });
        assert_eq!(all.unwrap(), vec![1; 60]);
        assert!(largest <= 8, "{largest} places of 10 ms are more than 0.08 s");
    }

    #[test]
    fn ask_pattern_shader_compiles_without_card() {
        let compiler = rendom_shader::Compiler::new().include_dir(rendom_core::SLANG_FOLDER);
        let stub = "module film_field;\nimport film;\npublic FieldPoint fieldAt(float3 p, FilmMoment m) { FieldPoint f; f.distance = length(p) - 1.0; f.object = 1; f.pattern_point = p + float3(10.0, 0.0, 0.0); return f; }\n";
        let source = rendom_shader::ShaderSource::file("<rendom>/render/ask_pattern.slang")
            .include_dir(rendom_core::SLANG_FOLDER)
            .with_file("film_field.slang", stub);
        let shader = compiler.compile(&source).expect("ask_pattern.slang compiles");
        assert!(!shader.binary(Default::default()).unwrap().is_empty());
    }
}
