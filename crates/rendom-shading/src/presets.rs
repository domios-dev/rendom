//! Named starting points (presets) for materials, lights, sky, fog and finish, as plain data.
//!
//! A scene writes `"preset": "wet_slate"` with optional overrides beside it (or under `"values"`).
//! `rendom-cli` unfolds presets before the scene is read, so the renderer learns nothing new.

use serde_json::{Map, Value as Json, json};

/// Value of one parameter inside a [`Preset`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PresetValue {
    /// One scalar number.
    Number(f32),
    /// Three numbers: linear RGB colour, direction vector, or world position in metres.
    Three([f32; 3]),
}

impl PresetValue {
    /// Converts to clean JSON numbers without f32-to-f64 binary noise.
    pub fn to_json(self) -> Json {
        let num = |v: f32| {
            v.to_string()
                .parse::<f64>()
                .map_or(Json::Null, |n| json!(n))
        };
        match self {
            Self::Number(x) => num(x),
            Self::Three([x, y, z]) => json!([num(x), num(y), num(z)]),
        }
    }
}

/// One named preset for a material, light, sky, moon, fog, or finish look.
#[derive(Clone, Copy, Debug)]
pub struct Preset {
    /// Stable name written under `"preset"` in `scene.json`.
    pub name: &'static str,
    /// Built-in look kind (e.g. `"material.slate"`, `"light.key"`, `"air.fog"`).
    pub kind: &'static str,
    /// Short grouping: `"material"`, `"light"`, `"air"`, or `"picture"`.
    pub category: &'static str,
    /// One plain-English sentence saying what it looks like.
    pub about: &'static str,
    /// Parameter values that define this preset (overrides in `scene.json` win over these).
    pub values: &'static [(&'static str, PresetValue)],
}

impl Preset {
    /// Returns this preset's parameter values as a JSON object ready for merging overrides.
    pub fn values_json(&self) -> Map<String, Json> {
        let mut map = Map::with_capacity(self.values.len());
        for &(key, val) in self.values {
            map.insert(key.to_owned(), val.to_json());
        }
        map
    }
}

use PresetValue::{Number as N, Three as T};

/// Every built-in preset, materials first, then lights, sky, moon, fog, and finish.
///
/// Stability rule: once a preset is on `main`, it keeps its picture forever so existing scenes
/// that name it stay unchanged; a better look gets a new preset name.
pub const PRESETS: &[Preset] = &[
    // --- Materials ---
    Preset {
        name: "wet_slate",
        kind: "material.slate",
        category: "material",
        about: "Dark blue-grey slate soaked by rain on both walls and tops, with organic wet patches.",
        values: &[
            ("soaked", N(0.60)),
            ("colour_dark", T([0.015, 0.028, 0.055])),
            ("colour_light", T([0.052, 0.098, 0.185])),
            ("tone_spread", N(0.34)),
            ("split_dark", N(0.90)),
        ],
    },
    Preset {
        name: "dry_slate",
        kind: "material.slate",
        category: "material",
        about: "Dry matte blue-grey masonry slate with dusty edges and crisp split joints.",
        values: &[
            ("wet", N(0.0)),
            ("roughness", N(0.72)),
            ("chalk", N(0.55)),
            ("tone_spread", N(0.34)),
            ("hew_depth", N(0.0038)),
        ],
    },
    Preset {
        name: "snowy_slate",
        kind: "material.slate",
        category: "material",
        about: "Cold winter slate dusted with snow on ledges and roofs, slightly damp beneath.",
        values: &[
            ("wet", N(0.25)),
            ("snow", N(0.65)),
            ("tone_spread", N(0.30)),
        ],
    },
    Preset {
        name: "warm_sandstone",
        kind: "material.honey",
        category: "material",
        about: "Dry golden honey sandstone with gentle colour clouds and lightly chipped edges.",
        values: &[
            ("colour_dark", T([0.360, 0.238, 0.128])),
            ("colour_light", T([0.710, 0.515, 0.305])),
            ("wet", N(0.0)),
            ("mottle", N(0.85)),
            ("chip_share", N(0.22)),
        ],
    },
    Preset {
        name: "cracked_slate",
        kind: "material.slate",
        category: "material",
        about: "Blue-grey slate split by thin dark cracks with pale broken edges, damp on top.",
        values: &[("crack", N(1.0)), ("wet", N(0.6)), ("split_share", N(0.35))],
    },
    Preset {
        name: "cracked_sandstone",
        kind: "material.honey",
        category: "material",
        about: "Dry golden sandstone with fine cracks and freshly broken edges.",
        values: &[("crack", N(1.0)), ("wet", N(0.0)), ("split_share", N(0.35))],
    },
    Preset {
        name: "wet_rock",
        kind: "material.rock",
        category: "material",
        about: "Dark rain-soaked cliff rock with coarse fractured facets and wet sheen on walls and ledges.",
        values: &[
            ("soaked", N(0.60)),
            ("hew_depth", N(0.020)),
            ("hew_size", N(0.55)),
        ],
    },
    Preset {
        name: "still_water",
        kind: "material.water",
        category: "material",
        about: "Dark glassy mirror water with faint slow ripples and wide calm patches.",
        values: &[
            ("ripple_height", N(0.0003)),
            ("roughness", N(0.035)),
            ("patches", N(0.75)),
        ],
    },
    Preset {
        name: "choppy_water",
        kind: "material.water",
        category: "material",
        about: "Wind-ruffled dark water that breaks reflections into shimmering bands.",
        values: &[
            ("ripple_height", N(0.0022)),
            ("ripple_size", N(0.24)),
            ("patches", N(0.30)),
        ],
    },
    Preset {
        name: "black_mirror",
        kind: "material.water",
        category: "material",
        about: "Black water like a mirror: long torn reflections, darker than what they show.",
        values: &[
            ("dark", N(0.25)),
            ("ripple_height", N(0.035)),
            ("ripple_size", N(5.0)),
            ("ripple_fine", N(0.3)),
            ("ripple_spread", N(40.0)),
            ("patch_size", N(20.0)),
            ("wind", N(90.0)),
        ],
    },
    Preset {
        name: "candle_window",
        kind: "material.pane",
        category: "material",
        about: "Warm golden candlelit window on an untinted pane, casting a gentle glow onto stone.",
        values: &[
            ("warmth", N(2500.0)),
            ("warmth_fall", N(280.0)),
            ("warmth_spread", N(140.0)),
            ("glow", N(2.0)),
            ("cast", N(1.35)),
            ("dark_share", N(0.12)),
            ("flame_size", N(0.45)),
        ],
    },
    Preset {
        name: "amber_window",
        kind: "material.pane",
        category: "material",
        about: "Deep amber hearth-lit window on an untinted pane, richer and warmer than a single candle.",
        values: &[
            ("warmth", N(2050.0)),
            ("warmth_fall", N(240.0)),
            ("warmth_spread", N(160.0)),
            ("glow", N(2.3)),
            ("cast", N(1.6)),
            ("dark_share", N(0.08)),
            ("flame_size", N(0.55)),
        ],
    },
    Preset {
        name: "cool_window",
        kind: "material.pane",
        category: "material",
        about: "Crisp cool blue-white moonlit window with quiet interior light and more dark panes.",
        values: &[
            ("warmth", N(8500.0)),
            ("warmth_fall", N(150.0)),
            ("glow", N(1.0)),
            ("cast", N(0.4)),
            ("dark_share", N(0.25)),
        ],
    },
    Preset {
        name: "forged_iron",
        kind: "material.metal",
        category: "material",
        about: "Dark hand-forged iron with hammer marks and patchy forge scale.",
        values: &[
            ("roughness", N(0.34)),
            ("scale", N(0.50)),
            ("hammer_depth", N(0.0022)),
        ],
    },
    Preset {
        name: "charcoal",
        kind: "material.plain",
        category: "material",
        about: "Matte dark charcoal surface for tables, stages, and dark backdrops.",
        values: &[
            ("colour", T([0.025, 0.027, 0.032])),
            ("roughness", N(0.82)),
        ],
    },
    Preset {
        name: "turf",
        kind: "material.plain",
        category: "material",
        about: "Muted matte moss-green lawn that stays dark and grounded under night or twilight.",
        values: &[
            ("colour", T([0.045, 0.082, 0.035])),
            ("roughness", N(0.88)),
            ("chalk", N(0.65)),
        ],
    },
    // --- Lights, Sky, Moon, Fog, Finish ---
    Preset {
        name: "moonlight",
        kind: "light.key",
        category: "light",
        about: "Crisp cool blue-silver key light from high left, giving clear nocturnal shadows.",
        values: &[
            ("direction", T([-0.65, 0.55, 0.52])),
            ("colour", T([0.62, 0.80, 1.0])),
            ("strength", N(1.8)),
            ("size", N(2.5)),
        ],
    },
    Preset {
        name: "warm_sun",
        kind: "light.key",
        category: "light",
        about: "Low golden sunlight with sharp warm highlights and long shadows.",
        values: &[
            ("direction", T([-0.75, -0.45, 0.48])),
            ("colour", T([1.0, 0.82, 0.58])),
            ("strength", N(2.6)),
            ("size", N(1.2)),
        ],
    },
    Preset {
        name: "overcast_key",
        kind: "light.key",
        category: "light",
        about: "Soft broad overhead cloud light with very gentle shadows.",
        values: &[
            ("direction", T([-0.20, -0.20, 0.96])),
            ("colour", T([0.85, 0.90, 0.98])),
            ("strength", N(1.3)),
            ("size", N(35.0)),
        ],
    },
    Preset {
        name: "moon_behind",
        kind: "light.key",
        category: "light",
        about: "Moonlight from behind a thing you name: sharp shafts in fog, bright edges on dark stones, no second moon in water.",
        values: &[
            ("colour", T([0.26, 0.56, 1.0])),
            ("strength", N(3.0)),
            ("size", N(1.0)),
            ("edges", N(2.5)),
            ("edge_wide", N(0.05)),
            ("glint", N(0.0)),
            ("aside", N(3.0)),
            ("above", N(1.6)),
        ],
    },
    Preset {
        name: "silver_rim",
        kind: "light.rim",
        category: "light",
        about: "Cool silver rim light from behind right to separate silhouettes from dark sky.",
        values: &[
            ("direction", T([0.62, 0.74, 0.30])),
            ("colour", T([0.55, 0.76, 1.0])),
            ("strength", N(1.1)),
            ("size", N(5.0)),
        ],
    },
    Preset {
        name: "warm_rim",
        kind: "light.rim",
        category: "light",
        about: "Warm golden rim light tracing the back edges of stone and silhouettes.",
        values: &[
            ("direction", T([0.60, 0.72, 0.34])),
            ("colour", T([1.0, 0.72, 0.40])),
            ("strength", N(1.2)),
            ("size", N(6.0)),
        ],
    },
    Preset {
        name: "warm_spot",
        kind: "light.spot",
        category: "light",
        about: "Warm downward spotlight cone that catches mist in a visible beam.",
        values: &[
            ("colour", T([1.0, 0.72, 0.42])),
            ("strength", N(3.0)),
            ("angle", N(30.0)),
            ("edge", N(0.40)),
            ("beam", N(1.2)),
        ],
    },
    Preset {
        name: "candle_lamp",
        kind: "light.small",
        category: "light",
        about: "Small warm point flame casting soft amber light nearby.",
        values: &[
            ("colour", T([1.0, 0.56, 0.22])),
            ("strength", N(2.0)),
            ("size", N(0.05)),
        ],
    },
    Preset {
        name: "night_sky",
        kind: "light.sky",
        category: "light",
        about: "Deep blue night sky with a faint horizon glow and subtle blue shadow fill.",
        values: &[
            ("low", T([0.015, 0.023, 0.037])),
            ("high", T([0.0016, 0.0026, 0.0044])),
            ("fill", T([0.004, 0.006, 0.010])),
            ("dawn", N(0.0)),
        ],
    },
    Preset {
        name: "moon_night",
        kind: "light.sky",
        category: "light",
        about: "Deep blue night that is bright enough low down for dark towers to stand out against it.",
        values: &[
            ("low", T([0.014, 0.042, 0.105])),
            ("high", T([0.0012, 0.005, 0.017])),
            ("fall", N(0.6)),
            ("fill", T([0.003, 0.006, 0.015])),
        ],
    },
    Preset {
        name: "dawn_sky",
        kind: "light.sky",
        category: "light",
        about: "Warm amber dawn brightening the horizon beneath a deep blue upper sky.",
        values: &[
            ("dawn", N(0.85)),
            ("fill", T([0.012, 0.014, 0.022])),
        ],
    },
    Preset {
        name: "full_moon",
        kind: "light.moon",
        category: "light",
        about: "Pale silver moon disc with faint surface plains and a soft atmospheric halo.",
        values: &[
            ("bright", N(3.0)),
            ("way", T([-0.08, 1.0, 0.19])),
            ("size", N(2.8)),
            ("halo", N(0.08)),
            ("halo_size", N(10.0)),
        ],
    },
    Preset {
        name: "poster_moon",
        kind: "light.moon",
        category: "light",
        about: "A huge soft moon with clear plains, to stand behind a thing you name.",
        values: &[
            ("bright", N(1.1)),
            ("size", N(10.5)),
            ("soft", N(0.03)),
            ("marks", N(1.0)),
            ("turn", N(70.0)),
            ("halo", N(0.04)),
            ("halo_size", N(14.0)),
            ("colour", T([0.62, 0.82, 1.0])),
            ("aside", N(3.0)),
            ("above", N(1.6)),
        ],
    },
    Preset {
        name: "ground_mist",
        kind: "air.fog",
        category: "air",
        about: "Patchy low mist hugging the ground or water with light distant haze.",
        values: &[
            ("dense", N(0.025)),
            ("height", N(2.8)),
            ("haze", N(0.0005)),
            ("patches", N(0.65)),
        ],
    },
    Preset {
        name: "moonlit_layers",
        kind: "air.fog",
        category: "air",
        about: "Deep blue night fog in layers, lit from behind, with dark shafts behind everything that stands in it.",
        values: &[
            ("dense", N(0.0036)),
            ("height", N(40.0)),
            ("haze", N(0.0001)),
            ("shafts", N(2.5)),
            ("key", N(0.05)),
            ("forward", N(0.75)),
            ("patches", N(1.0)),
            ("patch_size", N(90.0)),
            ("bands", N(0.005)),
            ("band_low", N(45.0)),
            ("band_high", N(85.0)),
            ("band_thick", N(8.0)),
            ("band_size", N(110.0)),
            ("drift", N(2.0)),
            ("far", N(900.0)),
            ("colour", T([0.001, 0.003, 0.01])),
        ],
    },
    Preset {
        name: "clear_night",
        kind: "air.fog",
        category: "air",
        about: "Crisp night air with just enough distant haze to separate depth.",
        values: &[
            ("dense", N(0.002)),
            ("height", N(3.0)),
            ("haze", N(0.0003)),
        ],
    },
    // --- Points in the air ---
    Preset {
        name: "floating_dust",
        kind: "material.dust",
        category: "material",
        about: "Fine dust that hangs in the light of lamps and windows and shines up against them.",
        values: &[("bright", N(1.6)), ("forward", N(0.55))],
    },
    Preset {
        name: "stone_dust",
        kind: "material.dust",
        category: "material",
        about: "Pale grey dust of broken stone, a soft cloud in the light and dim in the shadow.",
        values: &[
            ("colour", T([0.86, 0.80, 0.72])),
            ("bright", N(1.5)),
            ("forward", N(0.35)),
            ("thin", N(1.0)),
        ],
    },
    Preset {
        name: "falling_snow",
        kind: "material.dust",
        category: "material",
        about: "White soft flakes that look alike from all sides; near ones are large and out of focus.",
        values: &[
            ("colour", T([0.95, 0.97, 1.0])),
            ("bright", N(1.9)),
            ("forward", N(0.1)),
            ("soft", N(0.7)),
        ],
    },
    Preset {
        name: "sparks",
        kind: "material.dust",
        category: "material",
        about: "White-hot sparks that draw long thin strokes as they fly.",
        values: &[
            ("colour", T([1.0, 0.52, 0.16])),
            ("bright", N(0.0)),
            ("glow", N(5.0)),
            ("streak", N(2.0)),
            ("soft", N(0.4)),
        ],
    },
    Preset {
        name: "embers",
        kind: "material.dust",
        category: "material",
        about: "Slow red embers that glow by themselves, darker than sparks and round.",
        values: &[
            ("colour", T([1.0, 0.24, 0.05])),
            ("bright", N(0.6)),
            ("glow", N(2.4)),
            ("soft", N(0.8)),
        ],
    },
    Preset {
        name: "water_spray",
        kind: "material.dust",
        category: "material",
        about: "Fine drops torn off waves: nearly unseen, and bright with a light behind them.",
        values: &[
            ("colour", T([0.80, 0.90, 1.0])),
            ("bright", N(1.8)),
            ("forward", N(0.75)),
            ("streak", N(1.4)),
        ],
    },
    Preset {
        name: "film_finish",
        kind: "picture.finish",
        category: "picture",
        about: "Balanced film tone curve with gentle bloom around bright lights and fine grain.",
        values: &[
            ("exposure", N(0.0)),
            ("contrast", N(1.22)),
            ("bloom", N(0.045)),
            ("grain", N(0.014)),
        ],
    },
];

/// Looks up a built-in preset by exact name.
pub fn find(name: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.name == name)
}

/// Returns up to `limit` preset names nearest to `asked` by edit distance.
pub fn nearest(asked: &str, limit: usize) -> Vec<&'static str> {
    let query = asked.trim().to_ascii_lowercase();
    let mut ranked: Vec<(usize, &'static str)> = PRESETS
        .iter()
        .map(|p| (edit_distance(p.name, &query), p.name))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().take(limit).map(|(_, n)| n).collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b_chars.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut corner = row[0];
        row[0] = i + 1;
        for (j, &cb) in b_chars.iter().enumerate() {
            let prev = row[j + 1];
            let cost = usize::from(ca != cb);
            row[j + 1] = (corner + cost).min(prev + 1).min(row[j] + 1);
            corner = prev;
        }
    }
    row[b_chars.len()]
}
