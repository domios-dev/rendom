//! The last pass over the finished picture: the same scene and the same times in another style.
//!
//! A film names it in `film.picture`: a style of the engine ([`STYLES`]) or a Slang file of its own
//! with `film_picture`. It reads what `slang/styles/finished.slang` offers and never traces.
//!
//! Strokes belong to the thing: they lie at its place in the finished building and fly with each
//! stone. Paper and dots belong to the sheet and stand still. Edges are looked for in every sample.

use crate::look::{Bind, Compile, Film, Finished, Moment, Numbers, Seen, include, list};
use crate::world_strokes::WorldStrokeAsset;
use crate::{DETAIL_ROWS, SLANG_FOLDER};
use bytemuck::NoUninit;
use rendom_core::{Error, Failure, Knob, Name, Setting, TICKS_PER_SECOND};
use rendom_gpu::{Buffer, Device, Kernel};
use rendom_graph::{BufferId, Graph};
use rendom_scene::{FrameState, Look, Scene};
use rendom_shader::ShaderSource;
use std::path::Path;
use std::collections::BTreeMap;

/// Bytes of `Cell` times `PARTS`, of `Border`, `MacroSample`, `FastEdges` and `Air2` in slang/styles/records.slang.
const CELLS: u64 = 3 * 80;
const BORDER: u64 = 48;
const MACRO_SAMPLE: u64 = 48;
const FAST_EDGES: u64 = 48;
pub(crate) const FOG: u64 = 8;

/// A style that every film can name.
#[derive(Debug)]
pub struct Style {
    /// Its name in `film.picture`.
    pub name: &'static str,
    /// What it looks like.
    pub about: &'static str,
    file: &'static str,
    /// Its values; those that matter first.
    pub knobs: &'static [Knob],
    /// Defaults that differ from those of its knobs: a style may be another with other values.
    pub own: &'static [(&'static str, Setting)],
}

const WASH: &[Knob] = &[
    Knob::number(
        "line",
        "px of 1920",
        [0.0, 6.0],
        3.2,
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
        0.95,
        "how much pigment lies in the shadows",
    ),
    Knob::number(
        "bare",
        "share",
        [0.0, 1.0],
        0.6,
        "how much of the picture stays bare paper",
    ),
    Knob::number(
        "stroke",
        "px of 1920",
        [8.0, 120.0],
        40.0,
        "how wide the brush strokes are; those of the sky are five times as high",
    ),
    Knob::number(
        "edge",
        "share",
        [0.0, 1.0],
        0.6,
        "how dark the dried rim is where a wash ends",
    ),
    Knob::number(
        "second",
        "share",
        [0.0, 1.0],
        0.6,
        "how much of the second colour lies in the shadows, most of all near candles",
    ),
    Knob::number(
        "grain",
        "share",
        [0.0, 1.0],
        0.5,
        "how much the tooth of the paper shows",
    )
    .fine(),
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
        "how clearly single stones are drawn near the edge of the light",
    )
    .fine(),
    Knob::number(
        "far",
        "m",
        [1.0, 100000.0],
        160.0,
        "things further away than this get a thinner outline, three times as far away none",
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
        [0.340, 0.420, 0.580],
        "colour of one wash in the shadows",
    )
    .fine(),
    Knob::three(
        "shadow_two",
        "sRGB",
        [0.0, 1.0],
        [0.520, 0.440, 0.500],
        "the second colour in the shadows",
    )
    .fine(),
    Knob::three(
        "candle",
        "sRGB",
        [0.0, 1.0],
        [0.980, 0.700, 0.300],
        "colour of the wash where candles shine, and of the horizon at dawn",
    )
    .fine(),
    Knob::three(
        "dawn",
        "sRGB",
        [0.0, 1.0],
        [0.900, 0.600, 0.580],
        "colour of a warm sky above the horizon",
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
        "water",
        "share",
        [0.0, 1.0],
        0.45,
        "how much of the mirror in the water is printed",
    ),
    Knob::number(
        "fog",
        "share",
        [0.0, 2.0],
        1.0,
        "how large the dots in fog and night air are; there are three sizes",
    ),
    Knob::number(
        "half",
        "share",
        [0.0, 1.0],
        0.3,
        "how far the dots of the half shadow reach into the dark; 0 leaves hard shapes only",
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
        "share of width",
        [-0.5, 0.5],
        0.0,
        "how far the plate of the second ink lies to the right of its place; made for a track, and held on twos",
    ),
    Knob::number(
        "slide_y",
        "share of width",
        [-0.5, 0.5],
        0.0,
        "how far the plate of the second ink lies below its place; made for a track, and held on twos",
    ),
    Knob::number(
        "blue_x",
        "share of width",
        [-0.5, 0.5],
        0.0,
        "the same as slide_x for the plate of the first ink; the black lines stay",
    )
    .fine(),
    Knob::number(
        "blue_y",
        "share of width",
        [-0.5, 0.5],
        0.0,
        "the same as slide_y for the plate of the first ink; the black lines stay",
    )
    .fine(),
    Knob::number(
        "dot",
        "px of 1920",
        [4.0, 40.0],
        10.0,
        "how far the dots stand apart",
    )
    .fine(),
    Knob::number(
        "small",
        "m",
        [0.0, 200.0],
        0.7,
        "edges less deep than this have no line, so that the great shapes carry the picture",
    )
    .fine(),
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
        1.8,
        "how much corners are rounded and small bits left out",
    )
    .fine(),
    Knob::number(
        "far",
        "m",
        [1.0, 100000.0],
        160.0,
        "things further away than this get thinner lines, three times as far away none",
    )
    .fine(),
    Knob::number(
        "grain",
        "share",
        [0.0, 1.0],
        0.5,
        "how much the tooth of the sheet shows",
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

const PENCIL: &[Knob] = &[
    Knob::number(
        "line",
        "px of 1920",
        [0.0, 6.0],
        2.2,
        "how wide the pencil line is where it is widest",
    ),
    Knob::number(
        "dark",
        "share",
        [0.0, 2.0],
        1.0,
        "how dark the shading is; 0 leaves the lines alone",
    ),
    Knob::number(
        "bare",
        "share",
        [0.0, 1.0],
        0.6,
        "how much of the picture stays bare paper",
    ),
    Knob::number(
        "hatch",
        "px of 1920",
        [4.0, 40.0],
        9.0,
        "how far the lines of the hatching stand apart",
    ),
    Knob::number(
        "joints",
        "share",
        [0.0, 1.0],
        0.7,
        "how clearly single stones are drawn inside the outline",
    ),
    Knob::number(
        "grain",
        "share",
        [0.0, 1.0],
        0.7,
        "how much the lead catches on the tooth of the paper",
    ),
    Knob::number(
        "far",
        "m",
        [1.0, 100000.0],
        160.0,
        "things further away than this get a thinner line, three times as far away none",
    )
    .fine(),
    Knob::three(
        "paper",
        "sRGB",
        [0.0, 1.0],
        [0.945, 0.915, 0.850],
        "colour of the paper",
    )
    .fine(),
    Knob::three(
        "lead",
        "sRGB",
        [0.0, 1.0],
        [0.200, 0.200, 0.220],
        "colour of the pencil",
    )
    .fine(),
];

const GOUACHE: &[Knob] = &[
    Knob::number(
        "line",
        "px of 1920",
        [0.0, 6.0],
        1.15,
        "how wide the outline is on strong depth jumps; 0 draws none",
    ),
    Knob::number(
        "grain",
        "share",
        [0.0, 1.0],
        0.5,
        "how much the tooth of the paper shows",
    ),
    Knob::number(
        "paint",
        "share",
        [0.0, 1.0],
        0.0,
        "how much painted colour maps keep their own brush strokes and tone steps",
    ),
    Knob::three("sky_low", "sRGB", [0.0, 1.0], [0.990, 0.910, 0.695], "colour of the sky at the horizon").fine(),
    Knob::three("sky_mid", "sRGB", [0.0, 1.0], [0.945, 0.625, 0.495], "colour of the middle sky band").fine(),
    Knob::three("sky_high", "sRGB", [0.0, 1.0], [0.895, 0.510, 0.430], "colour of the upper sky").fine(),
    Knob::three("light_tint", "sRGB", [0.0, 1.0], [1.000, 0.940, 0.820], "tint of sunlit surfaces").fine(),
    Knob::three("shadow_tint", "sRGB", [0.0, 1.0], [0.560, 0.495, 0.720], "tint of shadowed surfaces").fine(),
    Knob::three("dark_shd", "sRGB", [0.0, 1.0], [0.095, 0.068, 0.148], "deepest shadow colour of dark materials").fine(),
    Knob::three("dark_mid", "sRGB", [0.0, 1.0], [0.240, 0.155, 0.335], "middle tone of dark materials").fine(),
    Knob::three("dark_lit", "sRGB", [0.0, 1.0], [0.495, 0.360, 0.540], "lit tone of dark materials").fine(),
    Knob::three("air_shd", "sRGB", [0.0, 1.0], [0.165, 0.435, 0.500], "shadow colour of distant aerial planes").fine(),
    Knob::three("air_lit", "sRGB", [0.0, 1.0], [0.585, 0.825, 0.795], "lit colour of distant aerial planes").fine(),
    Knob::three("water_near", "sRGB", [0.0, 1.0], [0.395, 0.735, 0.725], "colour of near water").fine(),
    Knob::three("water_far", "sRGB", [0.0, 1.0], [0.625, 0.845, 0.805], "colour of far water").fine(),
    Knob::three("glare", "sRGB", [0.0, 1.0], [0.996, 0.965, 0.825], "colour of sun glare on water and glowing lights").fine(),
];

const INK: &[Knob] = &[
    Knob::number(
        "line",
        "px of 1920",
        [0.0, 6.0],
        2.0,
        "how wide the calligraphic ink outline is; 0 draws none",
    ),
    Knob::number(
        "grain",
        "share",
        [0.0, 1.0],
        0.55,
        "how much the tooth and fibre of the rice paper show",
    ),
    Knob::number(
        "paint",
        "share",
        [0.0, 1.0],
        0.0,
        "how much painted colour maps keep their own brush strokes and tone steps",
    ),
    Knob::number(
        "wave_radius",
        "m",
        [0.0, 100000.0],
        0.0,
        "radius in metres of the world-space second-palette paint wave; 0 disables it",
    ),
    Knob::three("paper", "sRGB", [0.0, 1.0], [0.960, 0.942, 0.895], "bare paper colour (the light of the picture)").fine(),
    Knob::three("wash", "sRGB", [0.0, 1.0], [0.460, 0.455, 0.435], "diluted mid-grey wash colour").fine(),
    Knob::three("ink", "sRGB", [0.0, 1.0], [0.075, 0.072, 0.068], "dark sumi ink colour").fine(),
    Knob::three("accent", "sRGB", [0.0, 1.0], [0.820, 0.210, 0.140], "the one accent colour for warm focal subjects and lamps").fine(),
    Knob::three("wave_origin", "m", [-100000.0, 100000.0], [0.0, 0.0, 0.0], "world-space point from which the paint wave spreads").fine(),
    Knob::number("wave_edge", "m", [0.1, 200.0], 6.0, "width in metres of the torn world-fixed brush front and splashes ahead of the wave").fine(),
    Knob::three("wave_paper", "sRGB", [0.0, 1.0], [0.955, 0.948, 0.900], "bare paper colour behind the paint wave").fine(),
    Knob::three("wave_wash", "sRGB", [0.0, 1.0], [0.255, 0.435, 0.305], "mid wash colour behind the paint wave (lit planes and far stacks)").fine(),
    Knob::three("wave_ink", "sRGB", [0.0, 1.0], [0.055, 0.145, 0.095], "deep shadow ink colour behind the paint wave").fine(),
    Knob::three("wave_bright", "sRGB", [0.0, 1.0], [0.490, 0.625, 0.310], "lighter sky-catching highlight colour behind the paint wave").fine(),
    Knob::three("wave_rim", "sRGB", [0.0, 1.0], [0.955, 0.975, 0.905], "thin light crest rim running just ahead of the torn paint wave front").fine(),
    Knob::three("wave_sky", "sRGB", [0.0, 1.0], [0.865, 0.935, 0.875], "horizon air tint behind the paint wave while upper sky stays paper").fine(),
    Knob::number("freeze_time", "s", [0.0, 100000.0], 0.0, "when > 0, pins ink shader time to this second (for frozen camera turns)").fine(),
];

/// Every style of the engine.
pub const STYLES: [Style; 10] = [
    Style {
        name: "wash",
        about: "ink outline and washes on paper; bare paper is the light",
        file: "wash",
        knobs: WASH,
        own: &[],
    },
    Style {
        name: "pencil",
        about: "pencil line and hatching on the same paper, for plans and work in progress",
        file: "pencil",
        knobs: PENCIL,
        own: &[],
    },
    Style {
        name: "plates",
        about: "two flat inks on black, hard shapes of light, dots in fog and half shadow",
        file: "plates",
        knobs: PLATES,
        own: &[],
    },
    Style {
        name: "black_plate",
        about: "the black plate of the same print alone, on pale paper, for plans and work in progress",
        file: "plates",
        knobs: PLATES,
        own: &[
            ("ink_one", Setting::Three([0.860, 0.850, 0.810])),
            ("ink_two", Setting::Three([0.860, 0.850, 0.810])),
        ],
    },
    Style {
        name: "gouache",
        about: "bold opaque gouache planes with form-locked brushwork and warm evening palette",
        file: "gouache",
        knobs: GOUACHE,
        own: &[],
    },
    Style {
        name: "gouache_morning",
        about: "the same opaque gouache look in a cold morning palette",
        file: "gouache",
        knobs: GOUACHE,
        own: &[
            ("sky_low", Setting::Three([0.940, 0.925, 0.905])),
            ("sky_mid", Setting::Three([0.725, 0.825, 0.925])),
            ("sky_high", Setting::Three([0.470, 0.635, 0.820])),
            ("light_tint", Setting::Three([0.970, 0.985, 1.000])),
            ("shadow_tint", Setting::Three([0.430, 0.530, 0.740])),
            ("dark_shd", Setting::Three([0.068, 0.100, 0.165])),
            ("dark_mid", Setting::Three([0.165, 0.245, 0.375])),
            ("dark_lit", Setting::Three([0.375, 0.490, 0.635])),
            ("air_shd", Setting::Three([0.290, 0.425, 0.595])),
            ("air_lit", Setting::Three([0.735, 0.840, 0.925])),
            ("water_near", Setting::Three([0.265, 0.460, 0.625])),
            ("water_far", Setting::Three([0.615, 0.765, 0.875])),
            ("glare", Setting::Three([0.975, 0.985, 1.000])),
        ],
    },
    Style {
        name: "gouache_overcast",
        about: "the same opaque gouache look in an overcast green palette",
        file: "gouache",
        knobs: GOUACHE,
        own: &[
            ("sky_low", Setting::Three([0.855, 0.875, 0.825])),
            ("sky_mid", Setting::Three([0.725, 0.765, 0.720])),
            ("sky_high", Setting::Three([0.575, 0.635, 0.605])),
            ("light_tint", Setting::Three([0.955, 0.980, 0.925])),
            ("shadow_tint", Setting::Three([0.460, 0.555, 0.505])),
            ("dark_shd", Setting::Three([0.080, 0.125, 0.105])),
            ("dark_mid", Setting::Three([0.195, 0.285, 0.240])),
            ("dark_lit", Setting::Three([0.415, 0.515, 0.450])),
            ("air_shd", Setting::Three([0.305, 0.425, 0.380])),
            ("air_lit", Setting::Three([0.675, 0.765, 0.715])),
            ("water_near", Setting::Three([0.265, 0.405, 0.365])),
            ("water_far", Setting::Three([0.560, 0.675, 0.625])),
            ("glare", Setting::Three([0.925, 0.955, 0.895])),
        ],
    },
    Style {
        name: "ink",
        about: "sumi ink washes on warm rice paper with one vermilion accent",
        file: "ink",
        knobs: INK,
        own: &[],
    },
    Style {
        name: "ink_indigo",
        about: "the same ink wash look in deep indigo with one warm gold accent",
        file: "ink",
        knobs: INK,
        own: &[
            ("paper", Setting::Three([0.945, 0.958, 0.975])),
            ("wash", Setting::Three([0.380, 0.465, 0.575])),
            ("ink", Setting::Three([0.055, 0.095, 0.175])),
            ("accent", Setting::Three([0.880, 0.630, 0.140])),
        ],
    },
    Style {
        name: "ink_sepia",
        about: "the same ink wash look in warm sepia with one muted moss accent",
        file: "ink",
        knobs: INK,
        own: &[
            ("paper", Setting::Three([0.955, 0.925, 0.860])),
            ("wash", Setting::Three([0.500, 0.425, 0.355])),
            ("ink", Setting::Three([0.145, 0.095, 0.068])),
            ("accent", Setting::Three([0.240, 0.480, 0.370])),
        ],
    },
];

/// Values that are held for two frames each, as a hand would move a plate.
pub const ON_TWOS: [&str; 4] = ["slide_x", "slide_y", "blue_x", "blue_y"];

/// The start of the name of a track that moves a value of the last pass.
pub const TRACK: &str = "picture.";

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
            let default = style.default_of(knob);
            match given
                .transpose()
                .and_then(|given| knob.setting(given.or(default)))
            {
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
        lights: None,
        behind: None,
        picture: Vec::new(),
        light_mode: None,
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
    let spared = &scene.film.picture_spared;
    for name in spared.iter().filter(|n| scene.object(n.as_str()).is_none()) {
        let mut near: Vec<&str> = scene.objects.iter().map(|o| o.name.as_str()).collect();
        near.sort_by_key(|k| std::cmp::Reverse(crate::kinds::alike(k, name.as_str())));
        near.truncate(4);
        errors.push(refused(
            &format!("film.picture_spared names \"{name}\", and there is no such object"),
            format!("nearest names: {}", near.join(", ")),
        ));
    }
    if spared.len() > 4 {
        errors.push(refused(
            &format!("film.picture_spared names {} objects", spared.len()),
            "name four at most".into(),
        ));
    }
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
    spared: [u32; 4],
    axes: [[f32; 4]; 3],
    objects: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct FastPrep {
    full_size: [u32; 2],
    half_size: [u32; 2],
    qtr_size: [u32; 2],
    pixel: f32,
    detail_pixel: f32,
    unit: f32,
    focus: f32,
    objects: u32,
    _pad: u32,
    spared: [u32; 4],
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
    spared: [u32; 4],
    unit: f32,
    sun: [f32; 4],
    focus: f32,
    objects: u32,
    half_size: [u32; 2],
    qtr_size: [u32; 2],
    _pad2: [u32; 2],
    cam_pos: [f32; 4],
    wind: [f32; 4],
}

/// What the samples of a frame leave for the last pass.
#[derive(Clone, Copy)]
pub struct Kept {
    cells: BufferId,
    borders: BufferId,
    fog: BufferId,
}

/// Ink-specific crumb cleanup + morphological contour AA kernels for `Way::Fast`.
struct InkPostKernels {
    clean: Kernel,
    aa: Kernel,
    aa_u8: Kernel,
}

/// Fast half/quarter-res style prepasses + direct-to-RGBA8 kernel for `Way::Fast`.
struct FastKernels {
    gather_half: Option<Kernel>,
    edges_h: Option<Kernel>,
    edges_v: Option<Kernel>,
    macro_h: Option<Kernel>,
    macro_v: Option<Kernel>,
    last_u8: Option<Kernel>,
    ink_post: Option<InkPostKernels>,
    uses_colour: bool,
    uses_edges: bool,
    uses_macro: bool,
}

struct FastPlan {
    batch: Vec<ShaderSource>,
    numbers: Numbers,
    world_strokes: Option<WorldStrokeAsset>,
    is_ink: bool,
    uses_colour: bool,
    uses_edges: bool,
    uses_macro: bool,
}

/// The last pass of a film that has one.
pub struct Last<'a> {
    film: Film<'a>,
    gather: Option<Kernel>,
    last: Kernel,
    fast: Option<FastKernels>,
    /// Behind the names of its shader.
    numbers: Numbers,
    copies: Option<Buffer>,
    world_strokes: Option<WorldStrokeAsset>,
}

/// The numbers of the objects without a line.
fn spared(scene: &Scene) -> [u32; 4] {
    let mut ids = scene.film.picture_spared.iter().map(|n| n.object_id().0);
    std::array::from_fn(|_| ids.next().unwrap_or(0))
}

fn axes(state: &FrameState, size: [u32; 2]) -> [[f32; 4]; 3] {
    let shape = size[0] as f32 / size[1] as f32;
    state.camera.frame(shape).map(|[x, y, z]| [x, y, z, 0.0])
}

/// Steady depth reference (metres) for a shot: initial camera-to-target distance of this shot.
fn shot_depth_scale(scene: &Scene, state: &FrameState) -> f32 {
    let cam = scene
        .shots
        .iter()
        .find(|s| s.name == state.shot)
        .and_then(|s| s.camera.first())
        .map(|k| &k.camera)
        .unwrap_or(&state.camera);
    let dx = cam.target[0] - cam.pos[0];
    let dy = cam.target[1] - cam.pos[1];
    let dz = cam.target[2] - cam.pos[2];
    (dx * dx + dy * dy + dz * dz).sqrt().max(0.05)
}

/// Steady world wind vector (m/s) + turbulence for painted air/fog drift.
fn wind_drift(scene: &Scene) -> [f32; 4] {
    scene.wind.as_ref().map_or([0.0; 4], |w| {
        let s = w.settings();
        let rad = s.direction.to_radians();
        [s.speed * rad.cos(), s.speed * rad.sin(), 0.0, s.turbulence]
    })
}

impl Style {
    /// The value of a knob when nobody gives one, in this style.
    pub fn default_of(&self, knob: &Knob) -> Option<Setting> {
        let own = self.own.iter().find(|(name, _)| *name == knob.name);
        own.map(|(_, value)| value.clone())
            .or_else(|| knob.default.clone())
    }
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
                .include_dir(SLANG_FOLDER)
                .include_dir(format!("{SLANG_FOLDER}/styles"));
            for (name, text) in rendom_shading::slang_files() {
                source = source.with_file(name, text);
            }
            match film.scene.copy_bits() {
                0 => source,
                bits => source.define("COPY_BITS", bits),
            }
        };
        let world_strokes = match film.scene.film.picture_strokes.as_deref() {
            Some(file) => Some(WorldStrokeAsset::load(film.folder, file)?),
            None => None,
        };
        let last = match &world_strokes {
            Some(ws) => ws.define_on(source("last")),
            None => source("last"),
        };
        let names = |file: &Path| (film.names)(film.scene, Some(&look), file, film.folder);
        let (last, names) = match film.scene.film.picture_file() {
            Some(file) => {
                let path = film.folder.join(file);
                if !path.is_file() {
                    return Err(Error::new(
                        Failure::NotFound,
                        "look.no_shader",
                        format!("film.picture names {}, which is not there", path.display()),
                        "write the file, or correct its name; it is relative to the scene file",
                    ));
                }
                let last = last
                    .with_file("film_picture.slang", include(&path))
                    .include_dir(path.parent().unwrap_or(film.folder));
                (last, names(&path)?)
            }
            None => {
                let name = film.scene.film.picture.as_deref().unwrap_or_default();
                let style = STYLES.iter().find(|s| s.name == name);
                let file = style.expect("settings has seen it").file;
                // it lies beside `last.slang`
                let last = last.with_file("film_picture.slang", format!("#include \"{file}.slang\"\n"));
                (last, names(Path::new(&format!("{SLANG_FOLDER}/styles/{file}.slang")))?)
            }
        };
        let both = [source("gather"), last.with_file("names.slang", names.text)];
        let mut made = compile(&both)?.into_iter();
        let mut take = || made.next().expect("one kernel for each source");
        Ok(Some(Self {
            film,
            gather: Some(take()),
            last: take(),
            fast: None,
            numbers: names.numbers,
            copies: None,
            world_strokes,
        }))
    }

    fn fast_plan(film: Film<'a>, has_overpaint: bool) -> Result<Option<FastPlan>, Error> {
        if let Some(error) = Error::all(check(film.scene)) {
            return Err(error);
        }
        let Some(look) = settings(film.scene, &BTreeMap::new())? else {
            return Ok(None);
        };
        let copy_bits = film.scene.copy_bits();
        let source = |file: &str, needs_copies: bool| {
            let mut source = ShaderSource::file(format!("{SLANG_FOLDER}/styles/{file}.slang"))
                .include_dir(rendom_core::SLANG_FOLDER)
                .include_dir(SLANG_FOLDER)
                .include_dir(format!("{SLANG_FOLDER}/styles"));
            for (name, text) in rendom_shading::slang_files() {
                source = source.with_file(name, text);
            }
            if needs_copies && copy_bits != 0 {
                source = source.define("COPY_BITS", copy_bits);
            }
            source
        };
        let world_strokes = match film.scene.film.picture_strokes.as_deref() {
            Some(file) => Some(WorldStrokeAsset::load(film.folder, file)?),
            None => None,
        };
        let mut last_base = match &world_strokes {
            Some(ws) => ws.define_on(source("last", true).define("FAST_STYLE", 1)),
            None => source("last", true).define("FAST_STYLE", 1),
        };
        if has_overpaint {
            last_base = last_base.define("HAS_OVERPAINT", 1);
        }
        let names = |file: &Path| (film.names)(film.scene, Some(&look), file, film.folder);
        let (last_base, names, style_text) = match film.scene.film.picture_file() {
            Some(file) => {
                let path = film.folder.join(file);
                if !path.is_file() {
                    return Err(Error::new(
                        Failure::NotFound,
                        "look.no_shader",
                        format!("film.picture names {}, which is not there", path.display()),
                        "write the file, or correct its name; it is relative to the scene file",
                    ));
                }
                let last_base = last_base
                    .with_file("film_picture.slang", include(&path))
                    .include_dir(path.parent().unwrap_or(film.folder));
                let n = names(&path)?;
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                (last_base, n, text)
            }
            None => {
                let name = film.scene.film.picture.as_deref().unwrap_or_default();
                let style = STYLES.iter().find(|s| s.name == name);
                let file = style.expect("settings has seen it").file;
                let path = std::path::PathBuf::from(format!("{SLANG_FOLDER}/styles/{file}.slang"));
                let last_base = last_base.with_file("film_picture.slang", format!("#include \"{file}.slang\"\n"));
                let n = names(&path)?;
                let text = match file {
                    "wash" => include_str!("../slang/styles/wash.slang"),
                    "plates" => include_str!("../slang/styles/plates.slang"),
                    "pencil" => include_str!("../slang/styles/pencil.slang"),
                    "gouache" => include_str!("../slang/styles/gouache.slang"),
                    "ink" => include_str!("../slang/styles/ink.slang"),
                    _ => "",
                }
                .to_string();
                (last_base, n, text)
            }
        };
        let is_ink = film.scene.film.picture_file().is_none()
            && matches!(
                film.scene.film.picture.as_deref(),
                Some("ink" | "ink_indigo" | "ink_sepia")
            );
        let uses_colour = style_text.contains("pictureColour");
        let uses_edges = !is_ink && style_text.contains("pictureEdges");
        let uses_macro = is_ink || style_text.contains("pictureMacro") || style_text.contains("pictureInkMacro");
        let prep_copies = source("fast_prep", true);
        let prep_plain = source("fast_prep", false);
        let mut batch = Vec::with_capacity(7);
        if is_ink {
            // Heaviest shaders first so parallel workers compile ink + INK_MACRO_SEP + ink_post in one wave;
            // other styles never compile INK_MACRO_SEP or ink_post.
            let last_raw = last_base
                .define("OUTPUT_INK_RAW", 1)
                .with_file("names.slang", names.text.clone());
            let post_base = source("ink_post", false)
                .define("FAST_STYLE", 1)
                .with_file("names.slang", names.text);
            batch.push(last_raw);
            batch.push(prep_copies.define("GATHER_HALF", 1).define("INK_GATHER", 1));
            batch.push(prep_plain.clone().define("INK_MACRO_SEP", 1).define("AXIS", 0));
            batch.push(prep_plain.define("INK_MACRO_SEP", 1).define("AXIS", 1));
            batch.push(post_base.clone().define("INK_CLEAN", 1));
            batch.push(post_base.clone().define("INK_AA", 1));
            batch.push(post_base.define("INK_AA", 1).define("OUTPUT_U8", 1));
        } else {
            let last_f32 = last_base.clone().with_file("names.slang", names.text.clone());
            let last_u8 = last_base.define("OUTPUT_U8", 1).with_file("names.slang", names.text);
            // Heaviest shaders first so parallel workers never leave a style shader as the tail straggler.
            batch.push(last_f32);
            batch.push(last_u8);
            if uses_edges || uses_macro {
                batch.push(prep_copies.define("GATHER_HALF", 1));
            }
            if uses_edges {
                batch.push(prep_plain.clone().define("EDGES_SEP", 1).define("AXIS", 0));
                batch.push(prep_plain.clone().define("EDGES_SEP", 1).define("AXIS", 1));
            }
            if uses_macro {
                batch.push(prep_plain.clone().define("MACRO_SEP", 1).define("AXIS", 0));
                batch.push(prep_plain.define("MACRO_SEP", 1).define("AXIS", 1));
            }
        }
        Ok(Some(FastPlan {
            batch,
            numbers: names.numbers,
            world_strokes,
            is_ink,
            uses_colour,
            uses_edges,
            uses_macro,
        }))
    }

    /// Shader sources needed by [`Last::new_fast`], so callers can pre-compile them in one parallel wave.
    pub fn fast_required_sources(film: Film<'a>) -> Result<Vec<ShaderSource>, Error> {
        Self::fast_required_sources_with(film, false)
    }

    /// Shader sources needed by [`Last::new_fast_with`], optionally enabling per-mesh overpaint compositing.
    pub fn fast_required_sources_with(
        film: Film<'a>,
        has_overpaint: bool,
    ) -> Result<Vec<ShaderSource>, Error> {
        Ok(Self::fast_plan(film, has_overpaint)?.map_or_else(Vec::new, |plan| plan.batch))
    }

    /// Compiles the fast half/quarter-res prepasses + direct-read full-res style kernels for `Way::Fast`.
    pub fn new_fast(film: Film<'a>, compile: Compile) -> Result<Option<Self>, Error> {
        Self::new_fast_with(film, false, compile)
    }

    /// Compiles fast style kernels, optionally enabling per-mesh overpaint compositing.
    pub fn new_fast_with(
        film: Film<'a>,
        has_overpaint: bool,
        compile: Compile,
    ) -> Result<Option<Self>, Error> {
        let Some(plan) = Self::fast_plan(film, has_overpaint)? else {
            return Ok(None);
        };
        let mut made = compile(&plan.batch)?.into_iter();
        let mut take = || made.next().expect("one kernel for each fast style source");
        if plan.is_ink {
            let last = take();
            let gather_half = Some(take());
            let macro_h = Some(take());
            let macro_v = Some(take());
            let clean = take();
            let aa = take();
            let aa_u8 = take();
            return Ok(Some(Self {
                film,
                gather: None,
                last,
                fast: Some(FastKernels {
                    gather_half,
                    edges_h: None,
                    edges_v: None,
                    macro_h,
                    macro_v,
                    last_u8: None,
                    ink_post: Some(InkPostKernels { clean, aa, aa_u8 }),
                    uses_colour: plan.uses_colour,
                    uses_edges: plan.uses_edges,
                    uses_macro: plan.uses_macro,
                }),
                numbers: plan.numbers,
                copies: None,
                world_strokes: plan.world_strokes,
            }));
        }
        let last = take();
        let last_u8 = Some(take());
        let gather_half = (plan.uses_edges || plan.uses_macro).then(&mut take);
        let (edges_h, edges_v) = if plan.uses_edges {
            (Some(take()), Some(take()))
        } else {
            (None, None)
        };
        let (macro_h, macro_v) = if plan.uses_macro {
            (Some(take()), Some(take()))
        } else {
            (None, None)
        };
        Ok(Some(Self {
            film,
            gather: None,
            last,
            fast: Some(FastKernels {
                gather_half,
                edges_h,
                edges_v,
                macro_h,
                macro_v,
                last_u8,
                ink_post: None,
                uses_colour: plan.uses_colour,
                uses_edges: plan.uses_edges,
                uses_macro: plan.uses_macro,
            }),
            numbers: plan.numbers,
            copies: None,
            world_strokes: plan.world_strokes,
        }))
    }

    /// True if the style shader calls `pictureColour` (needs bloom + tone-curve finish beforehand).
    pub fn wants_colour(&self) -> bool {
        self.fast
            .as_ref()
            .map_or(true, |fk| fk.uses_colour)
    }

    /// As [`Look::with_copies`](crate::Look::with_copies).
    pub fn with_copies(mut self, copies: Option<Buffer>) -> Self {
        self.copies = copies;
        self
    }

    /// Uploads static world-stroke or baked paint-layer buffers once onto GPU memory.
    pub fn with_gpu(mut self, gpu: &Device) -> Result<Self, Error> {
        if let Some(ws) = &mut self.world_strokes {
            ws.upload_static(gpu)?;
        }
        Ok(self)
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
            spared: spared(self.film.scene),
            axes: axes(m.state, m.size),
            objects: seen.objects,
            _pad: [0; 3],
        };
        let fog = seen
            .fog
            .expect("Look keeps the fog when film.picture is there");
        let copies = self.copies.as_ref().map_or(rest, |copies| g.buffer(copies));
        let gather = self.gather.as_ref().expect("Last::new used for Full gather");
        let mut pass = Bind::new(g, "picture.gather", gather)
            .constants("gather", &constants)
            .read("hits", seen.hits)
            .read("rest", rest)
            .read("copy_rest", copies)
            .read("shown", seen.shown)
            .read("style_named", seen.named)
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

    /// Runs half-res borders + quarter-res bilateral macro prepasses for `Way::Fast` (reads packed `FastHit` / `FastShown`).
    #[allow(clippy::too_many_arguments)]
    fn record_fast_prep(
        &self,
        g: &mut Graph,
        fk: &FastKernels,
        state: &FrameState,
        size: [u32; 2],
        hits: BufferId,
        shown: BufferId,
        now: BufferId,
        objects: u32,
        linear: BufferId,
        share: BufferId,
        rest: BufferId,
        copies: BufferId,
        need_edges: bool,
        need_macro: bool,
    ) -> ([u32; 2], [u32; 2], BufferId, BufferId) {
        let half = [size[0].div_ceil(2), size[1].div_ceil(2)];
        let qtr = [size[0].div_ceil(4), size[1].div_ceil(4)];
        let half_px = u64::from(half[0]) * u64::from(half[1]);
        let qtr_px = u64::from(qtr[0]) * u64::from(qtr[1]);
        let focus = shot_depth_scale(self.film.scene, state);
        let prep = FastPrep {
            full_size: size,
            half_size: half,
            qtr_size: qtr,
            pixel: state.camera.pixel_size(1.0, size[1]),
            detail_pixel: state.camera.pixel_size(1.0, DETAIL_ROWS),
            unit: size[1] as f32 / DETAIL_ROWS as f32,
            focus,
            objects,
            _pad: 0,
            spared: spared(self.film.scene),
        };
        if !need_edges && !need_macro {
            let dummy = g.temp_buffer("fast style dummy", 64);
            g.fill(dummy, 0);
            return (half, qtr, dummy, dummy);
        }
        let half_borders = g.temp_buffer("style half borders", BORDER * half_px);
        let half_macro = g.temp_buffer("style half macro", MACRO_SAMPLE * half_px);
        Bind::new(
            g,
            "picture.gather_half",
            fk.gather_half.as_ref().expect("gather_half compiled when edges/macro used"),
        )
            .constants("prep", &prep)
            .read("hits", hits)
            .read("rest", rest)
            .read("now", now)
            .read("copy_rest", copies)
            .read("shown", shown)
            .read("light", linear)
            .read("share", share)
            .write("half_borders", half_borders)
            .write("half_macro", half_macro)
            .threads(half);

        let fast_edges = if need_edges {
            let tmp = g.temp_buffer("style edges tmp", BORDER * half_px);
            let out = g.temp_buffer("style fast edges", FAST_EDGES * half_px);
            Bind::new(g, "picture.edges_h", fk.edges_h.as_ref().expect("edges_h compiled"))
                .constants("prep", &prep)
                .read("borders_in", half_borders)
                .write("borders_out", tmp)
                .threads(half);
            Bind::new(g, "picture.edges_v", fk.edges_v.as_ref().expect("edges_v compiled"))
                .constants("prep", &prep)
                .read("borders_in", tmp)
                .write("edges_out", out)
                .threads(half);
            out
        } else {
            let b = g.temp_buffer("style no edges", 64);
            g.fill(b, 0);
            b
        };

        let fast_macro = if need_macro {
            let tmp = g.temp_buffer("style macro tmp", MACRO_SAMPLE * qtr_px);
            let out = g.temp_buffer("style fast macro", MACRO_SAMPLE * qtr_px);
            Bind::new(g, "picture.macro_h", fk.macro_h.as_ref().expect("macro_h compiled"))
                .constants("prep", &prep)
                .read("macro_in", half_macro)
                .write("macro_out", tmp)
                .threads(qtr);
            Bind::new(g, "picture.macro_v", fk.macro_v.as_ref().expect("macro_v compiled"))
                .constants("prep", &prep)
                .read("macro_in", tmp)
                .write("macro_out", out)
                .threads(qtr);
            out
        } else {
            let b = g.temp_buffer("style no macro", 64);
            g.fill(b, 0);
            b
        };

        (half, qtr, fast_edges, fast_macro)
    }

    /// Runs the full `Way::Fast` style pass directly to packed `Rgba8` (4 B/px, zero RGB32F picture or pack_rgba8 pass!).
    #[allow(clippy::too_many_arguments)]
    pub fn finish_fast_u8(
        &self,
        g: &mut Graph,
        hits: BufferId,
        shown: BufferId,
        now: BufferId,
        named: BufferId,
        objects: u32,
        finished_colour: Option<BufferId>,
        linear: BufferId,
        share: BufferId,
        air: BufferId,
        overpaint: Option<BufferId>,
        rest: BufferId,
        state: &FrameState,
        held: &FrameState,
        size: [u32; 2],
        frame: u32,
    ) -> Result<BufferId, Error> {
        let fk = self.fast.as_ref().expect("Last::new_fast used for Way::Fast");
        let copies = self.copies.as_ref().map_or(rest, |copies| g.buffer(copies));
        let need_edges = fk.uses_edges;
        let need_macro = fk.uses_macro;
        let (half_size, qtr_size, fast_edges, fast_macro) = self.record_fast_prep(
            g, fk, state, size, hits, shown, now, objects, linear, share, rest, copies, need_edges, need_macro,
        );
        let look =
            settings(self.film.scene, &Self::tracks(state, held))?.expect("Last::new_fast has seen it");
        let values = list(g, "film values", &(self.numbers)(state, Some(&look)));
        let sun = match crate::aim::key_way(self.film.scene, state)? {
            Some([x, y, z]) => [x, y, z, 1.0],
            None => [0.619, -0.310, 0.722, 0.0],
        };
        let p = state.camera.pos;
        let constants = PictureFrame {
            size,
            samples: 1.0,
            pixel: state.camera.pixel_size(1.0, DETAIL_ROWS),
            axes: axes(state, size),
            tick: state.tick.0 as i32,
            frame,
            time: (state.tick.0 as f64 / TICKS_PER_SECOND as f64) as f32,
            spared: spared(self.film.scene),
            unit: size[1] as f32 / DETAIL_ROWS as f32,
            sun,
            focus: shot_depth_scale(self.film.scene, state),
            objects,
            half_size,
            qtr_size,
            _pad2: [0; 2],
            cam_pos: [p[0], p[1], p[2], 0.0],
            wind: wind_drift(self.film.scene),
        };
        let rgba8 = g.temp_buffer("styled rgba8", 4 * u64::from(size[0]) * u64::from(size[1]));
        let colour_buf = finished_colour.unwrap_or(linear);
        let prepared_ws = self.world_strokes.as_ref().map(|ws| ws.prepare(g, state, size));
        if let Some(ip) = &fk.ink_post {
            let px_count = u64::from(size[0]) * u64::from(size[1]);
            let ink_raw = g.temp_buffer("style ink raw", 16 * px_count);
            let ink_clean = g.temp_buffer("style ink clean", 16 * px_count);
            let mut pass = Bind::new(g, "picture", &self.last)
                .constants("picture", &constants)
                .read("finished_colour", colour_buf)
                .read("finished_linear", linear)
                .read("finished_share", share)
                .read("fast_hits", hits)
                .read("fast_shown", shown)
                .read("fast_now", now)
                .read("fast_named", named)
                .read("fast_edges", fast_edges)
                .read("fast_macro", fast_macro)
                .read("fast_air", air)
                .read("rest", rest)
                .read("copy_rest", copies)
                .read("film_values", values)
                .write("result_ink_raw", ink_raw);
            if let Some(ov) = overpaint {
                pass = pass.read("overpaint_px", ov);
            }
            if let Some(ws) = prepared_ws {
                pass = ws.bind(pass);
            }
            pass.threads(size);
            Bind::new(g, "picture.ink_clean", &ip.clean)
                .constants("picture", &constants)
                .read("ink_in", ink_raw)
                .write("ink_out", ink_clean)
                .threads(size);
            Bind::new(g, "picture.ink_aa", &ip.aa_u8)
                .constants("picture", &constants)
                .read("ink_in", ink_clean)
                .read("film_values", values)
                .write("result_rgba8", rgba8)
                .threads(size);
            return Ok(rgba8);
        }
        let mut pass = Bind::new(g, "picture", fk.last_u8.as_ref().expect("last_u8 compiled"))
            .constants("picture", &constants)
            .read("finished_colour", colour_buf)
            .read("finished_linear", linear)
            .read("finished_share", share)
            .read("fast_hits", hits)
            .read("fast_shown", shown)
            .read("fast_now", now)
            .read("fast_named", named)
            .read("fast_edges", fast_edges)
            .read("fast_macro", fast_macro)
            .read("fast_air", air)
            .read("rest", rest)
            .read("copy_rest", copies)
            .read("film_values", values)
            .write("result_rgba8", rgba8);
        if let Some(ov) = overpaint {
            pass = pass.read("overpaint_px", ov);
        }
        if let Some(ws) = prepared_ws {
            pass = ws.bind(pass);
        }
        pass.threads(size);
        Ok(rgba8)
    }

    /// Runs the full `Way::Fast` style pass to RGB32F `Finished` (for `GpuImage` or `FullLayers`).
    #[allow(clippy::too_many_arguments)]
    pub fn finish_fast(
        &self,
        g: &mut Graph,
        hits: BufferId,
        shown: BufferId,
        now: BufferId,
        named: BufferId,
        objects: u32,
        finished_colour: Option<BufferId>,
        linear: BufferId,
        share: BufferId,
        air: BufferId,
        overpaint: Option<BufferId>,
        rest: BufferId,
        state: &FrameState,
        held: &FrameState,
        size: [u32; 2],
        frame: u32,
    ) -> Result<Finished, Error> {
        let fk = self.fast.as_ref().expect("Last::new_fast used for Way::Fast");
        let copies = self.copies.as_ref().map_or(rest, |copies| g.buffer(copies));
        let need_edges = fk.uses_edges;
        let need_macro = fk.uses_macro;
        let (half_size, qtr_size, fast_edges, fast_macro) = self.record_fast_prep(
            g, fk, state, size, hits, shown, now, objects, linear, share, rest, copies, need_edges, need_macro,
        );
        let look =
            settings(self.film.scene, &Self::tracks(state, held))?.expect("Last::new_fast has seen it");
        let values = list(g, "film values", &(self.numbers)(state, Some(&look)));
        let sun = match crate::aim::key_way(self.film.scene, state)? {
            Some([x, y, z]) => [x, y, z, 1.0],
            None => [0.619, -0.310, 0.722, 0.0],
        };
        let p = state.camera.pos;
        let constants = PictureFrame {
            size,
            samples: 1.0,
            pixel: state.camera.pixel_size(1.0, DETAIL_ROWS),
            axes: axes(state, size),
            tick: state.tick.0 as i32,
            frame,
            time: (state.tick.0 as f64 / TICKS_PER_SECOND as f64) as f32,
            spared: spared(self.film.scene),
            unit: size[1] as f32 / DETAIL_ROWS as f32,
            sun,
            focus: shot_depth_scale(self.film.scene, state),
            objects,
            half_size,
            qtr_size,
            _pad2: [0; 2],
            cam_pos: [p[0], p[1], p[2], 0.0],
            wind: wind_drift(self.film.scene),
        };
        let bytes = 12 * u64::from(size[0]) * u64::from(size[1]);
        let picture = g.temp_buffer("styled", bytes);
        let styled_linear = g.temp_buffer("styled linear", bytes);
        let colour_buf = finished_colour.unwrap_or(linear);
        let prepared_ws = self.world_strokes.as_ref().map(|ws| ws.prepare(g, state, size));
        if let Some(ip) = &fk.ink_post {
            let px_count = u64::from(size[0]) * u64::from(size[1]);
            let ink_raw = g.temp_buffer("style ink raw", 16 * px_count);
            let ink_clean = g.temp_buffer("style ink clean", 16 * px_count);
            let mut pass = Bind::new(g, "picture", &self.last)
                .constants("picture", &constants)
                .read("finished_colour", colour_buf)
                .read("finished_linear", linear)
                .read("finished_share", share)
                .read("fast_hits", hits)
                .read("fast_shown", shown)
                .read("fast_now", now)
                .read("fast_named", named)
                .read("fast_edges", fast_edges)
                .read("fast_macro", fast_macro)
                .read("fast_air", air)
                .read("rest", rest)
                .read("copy_rest", copies)
                .read("film_values", values)
                .write("result_ink_raw", ink_raw);
            if let Some(ov) = overpaint {
                pass = pass.read("overpaint_px", ov);
            }
            if let Some(ws) = prepared_ws {
                pass = ws.bind(pass);
            }
            pass.threads(size);
            Bind::new(g, "picture.ink_clean", &ip.clean)
                .constants("picture", &constants)
                .read("ink_in", ink_raw)
                .write("ink_out", ink_clean)
                .threads(size);
            Bind::new(g, "picture.ink_aa", &ip.aa)
                .constants("picture", &constants)
                .read("ink_in", ink_clean)
                .read("film_values", values)
                .write("result", picture)
                .write("result_linear", styled_linear)
                .threads(size);
            return Ok(Finished {
                linear: styled_linear,
                picture,
                share,
            });
        }
        let mut pass = Bind::new(g, "picture", &self.last)
            .constants("picture", &constants)
            .read("finished_colour", colour_buf)
            .read("finished_linear", linear)
            .read("finished_share", share)
            .read("fast_hits", hits)
            .read("fast_shown", shown)
            .read("fast_now", now)
            .read("fast_named", named)
            .read("fast_edges", fast_edges)
            .read("fast_macro", fast_macro)
            .read("fast_air", air)
            .read("rest", rest)
            .read("copy_rest", copies)
            .read("film_values", values)
            .write("result", picture)
            .write("result_linear", styled_linear);
        if let Some(ov) = overpaint {
            pass = pass.read("overpaint_px", ov);
        }
        if let Some(ws) = prepared_ws {
            pass = ws.bind(pass);
        }
        pass.threads(size);
        Ok(Finished {
            linear: styled_linear,
            picture,
            share,
        })
    }

    /// The tracks at this frame, with those of the plates as they were at the last even one.
    fn tracks(state: &FrameState, held: &FrameState) -> BTreeMap<Name, f32> {
        let mut values = state.values.clone();
        for (name, value) in &mut values {
            let own = name.as_str().strip_prefix(TRACK);
            if own.is_some_and(|own| ON_TWOS.contains(&own)) {
                *value = held.values.get(name).copied().unwrap_or(*value);
            }
        }
        values
    }

    /// The picture in its style, in place of the finished one. `linear` holds the same picture as light.
    /// `held` is the state at the last even frame of the shot.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &self,
        g: &mut Graph,
        done: Finished,
        kept: Kept,
        rest: BufferId,
        state: &FrameState,
        held: &FrameState,
        size: [u32; 2],
        samples: u32,
        frame: u32,
    ) -> Result<Finished, Error> {
        let look =
            settings(self.film.scene, &Self::tracks(state, held))?.expect("Last::new has seen it");
        let values = list(g, "film values", &(self.numbers)(state, Some(&look)));
        let sun = match crate::aim::key_way(self.film.scene, state)? {
            Some([x, y, z]) => [x, y, z, 1.0],
            None => [0.619, -0.310, 0.722, 0.0],
        };
        let constants = PictureFrame {
            size,
            samples: samples as f32,
            pixel: state.camera.pixel_size(1.0, DETAIL_ROWS),
            axes: axes(state, size),
            tick: state.tick.0 as i32,
            frame,
            time: (state.tick.0 as f64 / TICKS_PER_SECOND as f64) as f32,
            spared: spared(self.film.scene),
            unit: size[1] as f32 / DETAIL_ROWS as f32,
            sun,
            focus: shot_depth_scale(self.film.scene, state),
            objects: 0,
            half_size: [0, 0],
            qtr_size: [0, 0],
            _pad2: [0; 2],
            cam_pos: [state.camera.pos[0], state.camera.pos[1], state.camera.pos[2], 0.0],
            wind: wind_drift(self.film.scene),
        };
        let bytes = 12 * u64::from(size[0]) * u64::from(size[1]);
        let picture = g.temp_buffer("styled", bytes);
        let linear = g.temp_buffer("styled linear", bytes);
        let copies = self.copies.as_ref().map_or(rest, |copies| g.buffer(copies));
        let prepared_ws = self.world_strokes.as_ref().map(|ws| ws.prepare(g, state, size));
        let mut pass = Bind::new(g, "picture", &self.last)
            .constants("picture", &constants)
            .read("finished_colour", done.picture)
            .read("finished_linear", done.linear)
            .read("finished_share", done.share)
            .read("fog_sum", kept.fog)
            .read("cells", kept.cells)
            .read("borders", kept.borders)
            .read("rest", rest)
            .read("copy_rest", copies)
            .read("film_values", values)
            .write("result", picture)
            .write("result_linear", linear);
        if let Some(ws) = prepared_ws {
            pass = ws.bind(pass);
        }
        pass.threads(size);
        Ok(Finished {
            linear,
            picture,
            share: done.share,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(film: &str) -> Scene {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");
        let text = std::fs::read_to_string(format!("{folder}/scene.json")).unwrap();
        let from = "\"film\": {\"distance\": \"field.slang\"}";
        assert!(text.contains(from));
        Scene::read(
            "scene.json",
            &text.replace(
                from,
                &format!("\"film\": {{\"distance\": \"field.slang\", {}", &film[1..]),
            ),
        )
        .unwrap()
    }

    fn wrong(film: &str) -> String {
        let errors = check(&scene(film));
        assert_eq!(errors.len(), 1, "{film}: {errors:?}");
        format!("{} {}", errors[0].message, errors[0].next)
    }

    #[test]
    fn every_knob_of_every_style_is_sound() {
        for style in &STYLES {
            assert!(style.knobs.iter().filter(|k| !k.fine).count() <= 7);
            for knob in style.knobs {
                assert_eq!(knob.check(), vec![], "{} {}", style.name, knob.name);
                assert!(knob.setting(style.default_of(knob)).is_ok());
                assert!(!knob.unit.is_empty());
            }
            let known = |name: &str| style.knobs.iter().any(|k| k.name == name);
            assert!(style.own.iter().all(|(name, _)| known(name)));
            let film = format!("{{\"picture\": \"{}\"}}", style.name);
            assert_eq!(check(&scene(&film)), vec![]);
        }
    }

    #[test]
    fn a_wrong_name_or_value_is_refused_with_the_right_one() {
        assert!(wrong(r#"{"picture": "wsh"}"#).contains("\"wash\""));
        let value = r#"{"picture": "wash", "picture_values": {"lines": 3}}"#;
        assert!(wrong(value).contains("nearest names: line"));
        let outside = r#"{"picture": "wash", "picture_values": {"bare": 7}}"#;
        assert!(wrong(outside).contains("0 to 1 share"));
        assert!(wrong(r#"{"picture_values": {"bare": 1}}"#).contains("without film.picture"));
        let spared = r#"{"picture": "wash", "picture_spared": ["still_bax"]}"#;
        assert!(wrong(spared).contains("nearest names: still_box"));
    }

    #[test]
    fn a_track_moves_a_value_and_plates_hold_it_on_twos() {
        let scene = scene(r#"{"picture": "plates"}"#);
        let name = |name: &str| Name::new(name).unwrap();
        let state = |x: f32| {
            let time =
                r#"{"rate": [24, 1], "end": 240000, "strikes": {"box.hit": 48000, "cut": 96000}}"#;
            let time = rendom_core::FilmTime::read("time.json", time).unwrap();
            let mut state =
                rendom_scene::state_at(&scene, &time.strikes, rendom_core::Tick(0)).unwrap();
            state.values =
                BTreeMap::from([(name("picture.slide_x"), x), (name("picture.light"), x)]);
            state
        };
        let tracks = Last::tracks(&state(0.2), &state(0.1));
        let look = settings(&scene, &tracks).unwrap().unwrap();
        assert_eq!(look.values[&name("slide_x")], [0.1]);
        assert_eq!(look.values[&name("light")], [0.2]);
        assert_eq!(look.values[&name("dot")], [10.0]);
    }
}
