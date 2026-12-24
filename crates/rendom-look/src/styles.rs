//! The last pass over the finished picture: the same scene and the same times in another style.
//!
//! A film names it in `film.picture`: a style of the engine ([`STYLES`]) or a Slang file of its own
//! with `film_picture`. It reads what `slang/styles/finished.slang` offers and never traces.
//!
//! Strokes belong to the thing: they lie at its place in the finished building and fly with each
//! stone. Paper and dots belong to the sheet and stand still. Edges are looked for in every sample.

use crate::look::{Bind, Compile, Film, Finished, Moment, Seen, include, list};
use crate::{DETAIL_ROWS, SLANG_FOLDER};
use bytemuck::NoUninit;
use rendom_core::{Error, Failure, Knob, Name, Setting, TICKS_PER_SECOND};
use rendom_gpu::Kernel;
use rendom_graph::{BufferId, Graph};
use rendom_scene::{FrameState, Look, Scene};
use rendom_shader::ShaderSource;
use std::collections::BTreeMap;

/// Bytes of `Cell` times `PARTS`, of `Border` and of `Air2` in slang/styles/records.slang.
const CELLS: u64 = 3 * 64;
const BORDER: u64 = 48;
pub(crate) const FOG: u64 = 8;

/// A style that every film can name.
#[derive(Debug)]
pub struct Style {
    /// Its name in `film.picture`, and that of its file in slang/styles.
    pub name: &'static str,
    /// What it looks like.
    pub about: &'static str,
    /// Its values; those that matter first.
    pub knobs: &'static [Knob],
}

const WASH: &[Knob] = &[
    Knob::number(
        "line",
        "px of 1920",
        [0.0, 6.0],
        3.4,
        "how wide the ink outline is where it is widest; 0 draws none",
    ),
    Knob::number(
        "pressure",
        "share",
        [0.0, 1.0],
        0.7,
        "how much the outline swells and thins along its way",
    ),
    Knob::number(
        "dark",
        "share",
        [0.2, 2.0],
        1.0,
        "how much pigment lies in the shadows",
    ),
    Knob::number(
        "bare",
        "share",
        [0.0, 1.0],
        0.5,
        "how much of the picture stays bare paper",
    ),
    Knob::number(
        "stroke",
        "px of 1920",
        [8.0, 120.0],
        34.0,
        "how wide the brush strokes are",
    ),
    Knob::number(
        "edge",
        "share",
        [0.0, 1.0],
        0.55,
        "how much pigment gathers in a dark rim where a wash ends",
    ),
    Knob::number(
        "grain",
        "share",
        [0.0, 1.0],
        0.5,
        "how much the tooth of the paper shows",
    ),
    Knob::number(
        "rough",
        "share",
        [0.0, 2.0],
        1.0,
        "how unevenly the washes lie; 0 is flat",
    )
    .fine(),
    Knob::number(
        "joints",
        "share",
        [0.0, 1.0],
        0.5,
        "how clearly single stones are drawn inside the outline",
    )
    .fine(),
    Knob::number(
        "far",
        "m",
        [1.0, 100000.0],
        160.0,
        "things further away than this get a thinner outline",
    )
    .fine(),
    Knob::number(
        "margin",
        "px of 1920",
        [0.0, 200.0],
        0.0,
        "how wide a border of bare paper the brush leaves around the picture",
    )
    .fine(),
    Knob::three(
        "paper",
        "sRGB",
        [0.0, 1.0],
        [0.945, 0.915, 0.850],
        "colour of the bare paper, and so of the light",
    )
    .fine(),
    Knob::three(
        "ink",
        "sRGB",
        [0.0, 1.0],
        [0.055, 0.060, 0.095],
        "colour of the outline",
    )
    .fine(),
    Knob::three(
        "shadow",
        "sRGB",
        [0.0, 1.0],
        [0.330, 0.400, 0.560],
        "colour of one wash in the shadows",
    )
    .fine(),
    Knob::three(
        "candle",
        "sRGB",
        [0.0, 1.0],
        [0.980, 0.700, 0.300],
        "colour of the wash where candles shine",
    )
    .fine(),
];

const PLATES: &[Knob] = &[
    Knob::number(
        "light",
        "share",
        [0.0, 1.0],
        0.55,
        "how much of the picture is solid first ink; the rest stays black",
    ),
    Knob::number(
        "half",
        "share",
        [0.0, 1.0],
        0.5,
        "how far the dots of the half shadow reach into the dark; 0 leaves hard shapes only",
    ),
    Knob::number(
        "fog",
        "share",
        [0.0, 2.0],
        1.0,
        "how large the dots in fog and night air are",
    ),
    Knob::number(
        "dot",
        "px of 1920",
        [4.0, 40.0],
        9.0,
        "how far the dots stand apart",
    ),
    Knob::number(
        "line",
        "px of 1920",
        [0.0, 6.0],
        2.6,
        "how wide the lines between and around the shapes are",
    ),
    Knob::number(
        "slide_x",
        "px of 1920",
        [-200.0, 200.0],
        0.0,
        "how far the second ink lies to the right of its place; made for a track",
    ),
    Knob::number(
        "slide_y",
        "px of 1920",
        [-200.0, 200.0],
        0.0,
        "how far the second ink lies below its place; made for a track",
    ),
    Knob::number(
        "joints",
        "px of 1920",
        [0.0, 4.0],
        0.7,
        "how wide the black cuts between single stones in the light are; 0 cuts none",
    )
    .fine(),
    Knob::number(
        "round",
        "px of 1920",
        [0.5, 5.0],
        1.6,
        "how much corners are rounded and small bits left out",
    )
    .fine(),
    Knob::number(
        "far",
        "m",
        [1.0, 100000.0],
        160.0,
        "things further away than this get thinner lines",
    )
    .fine(),
    Knob::number(
        "grain",
        "share",
        [0.0, 1.0],
        0.4,
        "how much the tooth of the sheet shows in solid ink",
    )
    .fine(),
    Knob::three(
        "ink_one",
        "sRGB",
        [0.0, 1.0],
        [0.690, 0.790, 0.900],
        "colour of the first ink: the light of the moon",
    )
    .fine(),
    Knob::three(
        "ink_two",
        "sRGB",
        [0.0, 1.0],
        [0.960, 0.640, 0.210],
        "colour of the second ink: the light of candles",
    )
    .fine(),
    Knob::three(
        "stock",
        "sRGB",
        [0.0, 1.0],
        [0.035, 0.037, 0.047],
        "colour of the black sheet",
    )
    .fine(),
];

/// Every style of the engine.
pub const STYLES: [Style; 2] = [
    Style {
        name: "wash",
        about: "ink outline and washes on paper; bare paper is the light",
        knobs: WASH,
    },
    Style {
        name: "plates",
        about: "two flat inks on black, hard shapes of light, dots in fog and half shadow",
        knobs: PLATES,
    },
];

/// The start of the name of a track that moves a value of the last pass.
const TRACK: &str = "picture.";

/// The values of the last pass at one moment, all of them, in the form of a look.
fn settings(scene: &Scene, tracks: &BTreeMap<Name, f32>) -> Result<Option<Look>, Error> {
    let film = &scene.film;
    let Some(picture) = &film.picture else {
        return match film.picture_values.is_empty() {
            true => Ok(None),
            false => Err(refused(
                "film.picture_values stand there without film.picture",
                format!("add \"picture\": {}", names()),
            )),
        };
    };
    let mut values = film.picture_values.clone();
    let mut errors = Vec::new();
    for (track, value) in tracks {
        let Some(name) = track.as_str().strip_prefix(TRACK) else {
            continue;
        };
        values.insert(Name::new(name)?, vec![*value]);
    }
    if film.picture_file().is_none() {
        let Some(style) = STYLES.iter().find(|s| s.name == picture) else {
            return Err(refused(
                &format!("there is no style \"{picture}\""),
                format!("take {}, or name a file that ends in .slang", names()),
            ));
        };
        let known = |name: &Name| style.knobs.iter().any(|k| k.name == name.as_str());
        for name in values.keys().filter(|name| !known(name)) {
            let mut near: Vec<&str> = style.knobs.iter().map(|k| k.name.as_ref()).collect();
            near.sort_by_key(|k| std::cmp::Reverse(crate::kinds::alike(k, name.as_str())));
            errors.push(refused(
                &format!("the style \"{picture}\" has no value \"{name}\""),
                format!("nearest names: {}", near[..4].join(", ")),
            ));
        }
        for knob in style.knobs {
            let name = Name::new(knob.name.as_ref())?;
            let given = values.get(&name).map(|v| match v[..] {
                [x] => Ok(Setting::Number(x)),
                [x, y, z] => Ok(Setting::Three([x, y, z])),
                _ => Err(refused(
                    &format!("\"{name}\" has {} numbers", v.len()),
                    format!("give \"{name}\" {}", knob.allowed()),
                )),
            });
            match given.transpose().and_then(|given| knob.setting(given)) {
                Ok(Setting::Number(x)) => drop(values.insert(name, vec![x])),
                Ok(Setting::Three(v)) => drop(values.insert(name, v.to_vec())),
                Ok(Setting::Word(_)) => {}
                Err(error) => errors.push(error),
            }
        }
    }
    let look = Look {
        kind: Name::new("material.film")?,
        surface: None,
        values,
    };
    Error::all(errors).map_or(Ok(Some(look)), Err)
}

fn refused(message: &str, next: String) -> Error {
    Error::new(Failure::Refused, "picture.wrong", message, next)
}

fn names() -> String {
    let names: Vec<String> = STYLES.iter().map(|s| format!("\"{}\"", s.name)).collect();
    names.join(" or ")
}

/// Everything that is wrong with the last pass of a scene; asks no card.
pub fn check(scene: &Scene) -> Vec<Error> {
    let mut errors: Vec<Error> = settings(scene, &BTreeMap::new())
        .err()
        .into_iter()
        .collect();
    if errors.is_empty() {
        for (track, keys) in &scene.tracks {
            if !track.as_str().starts_with(TRACK) || scene.film.picture.is_none() {
                continue;
            }
            let one = |v: f32| settings(scene, &BTreeMap::from([(track.clone(), v)])).err();
            errors.extend(keys.keys.iter().find_map(|key| one(key.value)));
        }
    }
    errors
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Gather {
    size: [u32; 2],
    sample: u32,
    pixel: f32,
    axes: [[f32; 4]; 3],
}

/// `PictureFrame` in slang/styles/finished.slang.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct PictureFrame {
    size: [u32; 2],
    samples: f32,
    pixel: f32,
    axes: [[f32; 4]; 3],
    tick: i32,
    frame: u32,
    time: f32,
    unit: f32,
}

/// What the samples of a frame leave for the last pass.
#[derive(Clone, Copy)]
pub struct Kept {
    cells: BufferId,
    borders: BufferId,
    fog: BufferId,
}

/// The last pass of a film that has one.
pub struct Last<'a> {
    film: Film<'a>,
    gather: Kernel,
    last: Kernel,
}

fn axes(state: &FrameState, size: [u32; 2]) -> [[f32; 4]; 3] {
    let shape = size[0] as f32 / size[1] as f32;
    state.camera.frame(shape).map(|[x, y, z]| [x, y, z, 0.0])
}

impl<'a> Last<'a> {
    /// Checks the values and compiles the pass. `None`: the film has none, and nothing is done for it.
    pub fn new(film: Film<'a>, compile: Compile) -> Result<Option<Self>, Error> {
        if let Some(error) = Error::all(check(film.scene)) {
            return Err(error);
        }
        let Some(look) = settings(film.scene, &BTreeMap::new())? else {
            return Ok(None);
        };
        let source = |file: &str| {
            let mut source = ShaderSource::file(format!("{SLANG_FOLDER}/styles/{file}.slang"))
                .include_dir(rendom_core::SLANG_FOLDER)
                .include_dir(format!("{SLANG_FOLDER}/styles"));
            for (name, text) in rendom_shading::slang_files() {
                source = source.with_file(name, text);
            }
            source
        };
        let path = match film.scene.film.picture_file() {
            Some(file) => film.folder.join(file),
            None => {
                let name = film.scene.film.picture.as_deref().unwrap_or_default();
                format!("{SLANG_FOLDER}/styles/{name}.slang").into()
            }
        };
        if !path.is_file() {
            return Err(Error::new(
                Failure::NotFound,
                "look.no_shader",
                format!("film.picture names {}, which is not there", path.display()),
                "write the file, or correct its name; it is relative to the scene file",
            ));
        }
        let last = source("last")
            .with_file("film_picture.slang", include(&path))
            .with_file("names.slang", (film.names)(film.scene, Some(&look))?)
            .include_dir(path.parent().unwrap_or(film.folder));
        Ok(Some(Self {
            film,
            gather: compile(&source("gather"))?,
            last: compile(&last)?,
        }))
    }

    /// Room for what the samples leave.
    pub fn keep(&self, g: &mut Graph, size: [u32; 2]) -> Kept {
        let mut room = |name: &str, bytes: u64| {
            g.temp_buffer(name, bytes * u64::from(size[0]) * u64::from(size[1]))
        };
        Kept {
            cells: room("picture cells", CELLS),
            borders: room("picture borders", BORDER),
            fog: room("picture fog", FOG),
        }
    }

    /// Adds a sample. Samples in the order 0, 1, 2 ...
    pub fn gather(&self, g: &mut Graph, m: &Moment, seen: &Seen, rest: BufferId, kept: Kept) {
        let constants = Gather {
            size: m.size,
            sample: m.sample,
            pixel: m.state.camera.pixel_size(1.0, m.size[1]),
            axes: axes(m.state, m.size),
        };
        let fog = seen
            .fog
            .expect("Look keeps the fog when film.picture is there");
        let mut pass = Bind::new(g, "picture.gather", &self.gather)
            .constants("gather", &constants)
            .read("hits", seen.hits)
            .read("rest", rest)
            .read("light", seen.light)
            .read("share", seen.share)
            .read("fog", fog);
        for (name, id) in [
            ("cells", kept.cells),
            ("borders", kept.borders),
            ("fog_sum", kept.fog),
        ] {
            pass = if m.sample == 0 {
                pass.write(name, id)
            } else {
                pass.update(name, id)
            };
        }
        pass.threads(m.size);
    }

    /// The picture in its style, in place of the finished one. `linear` holds the same picture as light.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &self,
        g: &mut Graph,
        done: Finished,
        kept: Kept,
        rest: BufferId,
        state: &FrameState,
        size: [u32; 2],
        samples: u32,
        frame: u32,
    ) -> Result<Finished, Error> {
        let look = settings(self.film.scene, &state.values)?.expect("Last::new has seen it");
        let values = list(g, "film values", &(self.film.values)(state, Some(&look)));
        let constants = PictureFrame {
            size,
            samples: samples as f32,
            pixel: state.camera.pixel_size(1.0, DETAIL_ROWS),
            axes: axes(state, size),
            tick: state.tick.0 as i32,
            frame,
            time: (state.tick.0 as f64 / TICKS_PER_SECOND as f64) as f32,
            unit: size[1] as f32 / DETAIL_ROWS as f32,
        };
        let bytes = 12 * u64::from(size[0]) * u64::from(size[1]);
        let picture = g.temp_buffer("styled", bytes);
        let linear = g.temp_buffer("styled linear", bytes);
        Bind::new(g, "picture", &self.last)
            .constants("picture", &constants)
            .read("finished_colour", done.picture)
            .read("finished_linear", done.linear)
            .read("finished_share", done.share)
            .read("fog_sum", kept.fog)
            .read("cells", kept.cells)
            .read("borders", kept.borders)
            .read("rest", rest)
            .read("film_values", values)
            .write("result", picture)
            .write("result_linear", linear)
            .threads(size);
        Ok(Finished {
            linear,
            picture,
            share: done.share,
        })
    }
}
