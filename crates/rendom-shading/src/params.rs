//! The one table of all parameters: name, unit, range, default and meaning. The Rust structs, the Slang structs, the
//! file format and the checks are all made from it.
use bytemuck::Pod;
use rendom_core::{Error, Failure};
use serde_json::{Map, Value as Json, json};
use std::fmt::Write;

/// What one parameter is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One `float`.
    Number,
    /// Three `float`: linear red, green and blue. A file may also say `"#C09058"`, as a screen shows it.
    Colour,
}

impl Kind {
    pub const fn words(self) -> usize {
        match self {
            Kind::Number => 1,
            Kind::Colour => 3,
        }
    }
    const fn slang(self) -> &'static str {
        match self {
            Kind::Number => "float",
            Kind::Colour => "float3",
        }
    }
}

/// The value of one parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    Number(f32),
    Colour([f32; 3]),
}

impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Value::Number(v)
    }
}
impl From<[f32; 3]> for Value {
    fn from(v: [f32; 3]) -> Self {
        Value::Colour(v)
    }
}

/// One row of the table.
#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub name: &'static str,
    pub kind: Kind,
    pub unit: &'static str,
    pub min: f32,
    pub max: f32,
    /// One default for each group of this type.
    pub defaults: &'static [[f32; 3]],
    pub help: &'static str,
}

impl Field {
    /// Converts this parameter row into a [`rendom_core::Knob`] for the given default column.
    pub fn to_knob(&self, column: usize, fine: bool) -> rendom_core::Knob {
        let default = self.defaults[column];
        let knob = match self.kind {
            Kind::Number => rendom_core::Knob::number(
                self.name,
                self.unit,
                [self.min, self.max],
                default[0],
                self.help,
            ),
            Kind::Colour => rendom_core::Knob::three(
                self.name,
                self.unit,
                [self.min, self.max],
                default,
                self.help,
            ),
        };
        if fine { knob.fine() } else { knob }
    }
}

/// A struct of parameters that lies the same way in Rust and in Slang. Made by [`param_block!`](crate::param_block).
pub trait ParamBlock: Pod {
    const NAME: &'static str;
    const FIELDS: &'static [Field];
}

/// One named block inside a [`ParamSet`], such as `slate`.
#[derive(Clone, Copy, Debug)]
pub struct Group {
    pub name: &'static str,
    /// Name of the struct in Slang.
    pub block: &'static str,
    pub fields: &'static [Field],
    /// Which of the defaults of each field.
    pub column: usize,
}

/// Everything one buffer holds. Made by [`param_set!`](crate::param_set).
pub trait ParamSet: Pod {
    const NAME: &'static str;
    const GROUPS: &'static [Group];

    fn defaults() -> Self {
        let mut s = Self::zeroed();
        let words: &mut [f32] = bytemuck::cast_slice_mut(std::slice::from_mut(&mut s));
        for r in rows::<Self>() {
            let d = r.field.defaults[r.group.column];
            words[r.word..r.word + r.field.kind.words()]
                .copy_from_slice(&d[..r.field.kind.words()]);
        }
        s
    }

    /// The value called `group.field`.
    fn get(&self, name: &str) -> Result<Value, Error> {
        let r = find::<Self>(name)?;
        let words: &[f32] = bytemuck::cast_slice(std::slice::from_ref(self));
        Ok(match r.field.kind {
            Kind::Number => Value::Number(words[r.word]),
            Kind::Colour => Value::Colour([words[r.word], words[r.word + 1], words[r.word + 2]]),
        })
    }

    /// Changes the value called `group.field`. A value outside its range is refused and nothing changes.
    fn set(&mut self, name: &str, value: impl Into<Value>) -> Result<(), Error> {
        let r = find::<Self>(name)?;
        let f = r.field;
        let v = match (f.kind, value.into()) {
            (Kind::Number, Value::Number(v)) => vec![v],
            (Kind::Colour, Value::Colour(v)) => v.to_vec(),
            (Kind::Number, _) => return Err(form(name, "a colour", "one number")),
            (Kind::Colour, _) => {
                return Err(form(
                    name,
                    "one number",
                    "a colour: [r, g, b] or \"#RRGGBB\"",
                ));
            }
        };
        if let Some(bad) = v.iter().find(|v| !(f.min..=f.max).contains(*v)) {
            return Err(Error::new(
                Failure::Refused,
                "param.outside_range",
                format!(
                    "{name} is {bad}, allowed is {} to {} ({}): {}",
                    f.min, f.max, f.unit, f.help
                ),
                format!(
                    "Give {name} a value from {} to {}; the default is {}.",
                    f.min,
                    f.max,
                    to_json(f.kind, &f.defaults[r.group.column])
                ),
            ));
        }
        let words: &mut [f32] = bytemuck::cast_slice_mut(std::slice::from_mut(self));
        words[r.word..r.word + v.len()].copy_from_slice(&v);
        Ok(())
    }

    /// Takes over the values of a file, `{"slate": {"roughness": 0.8, "colour_light": "#3A4A5E"}}`. What the file does
    /// not name stays as it is. When anything is wrong all mistakes are reported and nothing changes.
    fn read_json(&mut self, text: &str) -> Result<(), Error> {
        let file: Map<String, Json> = serde_json::from_str(text).map_err(|e| {
            Error::new(
                Failure::Usage,
                "param.no_json",
                format!("The parameters are not a JSON object: {e}"),
                "Write {\"slate\": {\"roughness\": 0.8}}; every name is in the table of parameters.",
            )
        })?;
        let mut new = *self;
        let mut errors = vec![];
        for (group, fields) in &file {
            let Some(fields) = fields.as_object() else {
                errors.push(form(group, "a single value", "an object of parameters"));
                continue;
            };
            for (field, v) in fields {
                let name = format!("{group}.{field}");
                if let Err(e) = from_json(&name, v).and_then(|v| new.set(&name, v)) {
                    errors.push(e);
                }
            }
        }
        match Error::all(errors) {
            Some(e) => Err(e),
            None => {
                *self = new;
                Ok(())
            }
        }
    }

    /// All values, in the form [`ParamSet::read_json`] reads.
    fn to_json(&self) -> Json {
        let words: &[f32] = bytemuck::cast_slice(std::slice::from_ref(self));
        let mut out = Map::new();
        for r in rows::<Self>() {
            let group = out.entry(r.group.name).or_insert_with(|| json!({}));
            group[r.field.name] = to_json(r.field.kind, &words[r.word..]);
        }
        Json::Object(out)
    }
}

/// One parameter of a set and where it lies.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub group: &'static Group,
    pub field: &'static Field,
    /// Place in the buffer, counted in words of four bytes.
    pub word: usize,
}

impl Row {
    pub fn name(&self) -> String {
        format!("{}.{}", self.group.name, self.field.name)
    }
}

/// All parameters of a set, in the order of the buffer.
pub fn rows<S: ParamSet>() -> impl Iterator<Item = Row> {
    let mut word = 0;
    S::GROUPS
        .iter()
        .flat_map(|g| g.fields.iter().map(move |f| (g, f)))
        .map(move |(group, field)| {
            let row = Row { group, field, word };
            word += field.kind.words();
            row
        })
}

/// The table for people, as Markdown.
pub fn table<S: ParamSet>() -> String {
    let mut out =
        String::from("| Name | Unit | Range | Default | Meaning |\n|---|---|---|---|---|\n");
    for r in rows::<S>() {
        let f = r.field;
        writeln!(
            out,
            "| `{}` | {} | {} to {} | {} | {} |",
            r.name(),
            f.unit,
            f.min,
            f.max,
            to_json(f.kind, &f.defaults[r.group.column]),
            f.help
        )
        .ok();
    }
    out
}

/// The Slang file with the structs of a set. `guard` keeps it from being included twice.
pub fn slang_file<S: ParamSet>(guard: &str) -> String {
    let mut out = format!(
        "// Written from the table of parameters in Rust; do not edit.\n#ifndef RENDOM_PARAMS_{guard}\n#define RENDOM_PARAMS_{guard}\n"
    );
    let mut done: Vec<&str> = vec![];
    for g in S::GROUPS {
        if done.contains(&g.block) {
            continue;
        }
        done.push(g.block);
        writeln!(out, "\nstruct {}\n{{", g.block).ok();
        for f in g.fields {
            writeln!(
                out,
                "    {} {};    // {}, {} to {}: {}",
                f.kind.slang(),
                f.name,
                f.unit,
                f.min,
                f.max,
                f.help
            )
            .ok();
        }
        out.push_str("};\n");
    }
    writeln!(out, "\nstruct {}\n{{", S::NAME).ok();
    for g in S::GROUPS {
        writeln!(out, "    {} {};", g.block, g.name).ok();
    }
    out.push_str("};\n#endif\n");
    out
}

fn find<S: ParamSet>(name: &str) -> Result<Row, Error> {
    rows::<S>().find(|r| r.name() == name).ok_or_else(|| {
        let mut near: Vec<_> = rows::<S>()
            .map(|r| r.name())
            .map(|n| (distance(&n, name), n))
            .collect();
        near.sort();
        let near: Vec<_> = near.into_iter().take(3).map(|(_, n)| n).collect();
        Error::new(
            Failure::NotFound,
            "param.unknown_name",
            format!("There is no parameter {name}"),
            format!("Nearest names: {}.", near.join(", ")),
        )
    })
}

/// How many letters must change to make one word of the other.
fn distance(a: &str, b: &str) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.bytes().enumerate() {
        let mut corner = row[0];
        row[0] = i + 1;
        for (j, y) in b.bytes().enumerate() {
            let old = row[j + 1];
            row[j + 1] = (corner + (x != y) as usize).min(old + 1).min(row[j] + 1);
            corner = old;
        }
    }
    row[b.len()]
}

fn form(name: &str, is: &str, wanted: &str) -> Error {
    Error::new(
        Failure::Refused,
        "param.wrong_form",
        format!("{name} is {is}, wanted is {wanted}"),
        format!("Write {name} as {wanted}."),
    )
}

fn from_json(name: &str, v: &Json) -> Result<Value, Error> {
    let bad = || form(name, &v.to_string(), "a number, [r, g, b] or \"#RRGGBB\"");
    match v {
        Json::Number(n) => Ok(Value::Number(n.as_f64().ok_or_else(bad)? as f32)),
        Json::Array(a) if a.len() == 3 => {
            let mut c = [0.0; 3];
            for (c, v) in c.iter_mut().zip(a) {
                *c = v.as_f64().ok_or_else(bad)? as f32;
            }
            Ok(Value::Colour(c))
        }
        Json::String(s) => {
            let digits = s.strip_prefix('#').filter(|d| d.len() == 6 && d.is_ascii());
            let n = digits
                .and_then(|d| u32::from_str_radix(d, 16).ok())
                .ok_or_else(bad)?;
            Ok(Value::Colour([16, 8, 0].map(|s| {
                let c = ((n >> s) & 255) as f32 / 255.0;
                if c <= 0.04045 {
                    c / 12.92
                } else {
                    ((c + 0.055) / 1.055).powf(2.4)
                }
            })))
        }
        _ => Err(bad()),
    }
}

fn to_json(kind: Kind, words: &[f32]) -> Json {
    // through the shortest text, so that 0.1 stays 0.1
    let n = |v: f32| {
        v.to_string()
            .parse::<f64>()
            .map_or(Json::Null, |v| json!(v))
    };
    match kind {
        Kind::Number => n(words[0]),
        Kind::Colour => json!([n(words[0]), n(words[1]), n(words[2])]),
    }
}

#[doc(hidden)]
#[macro_export]
macro_rules! param_kind {
    (type number) => {
        f32
    };
    (type colour) => {
        [f32; 3]
    };
    (kind number) => {
        $crate::params::Kind::Number
    };
    (kind colour) => {
        $crate::params::Kind::Colour
    };
    (value number $v:expr) => {
        [$v, 0.0, 0.0]
    };
    (value colour $v:expr) => {
        $v
    };
}

/// Declares a struct of parameters: `name: number "unit", min to max, [default for each group], "meaning";`
#[macro_export]
macro_rules! param_block {
    ($(#[$m:meta])* $name:ident {
        $($f:ident: $k:ident $unit:literal, $min:literal to $max:literal, [$($d:expr),+ $(,)?], $help:literal;)*
    }) => {
        $(#[$m])*
        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq, $crate::params::__bytemuck::Pod, $crate::params::__bytemuck::Zeroable)]
        #[bytemuck(crate = "::rendom_shading::params::__bytemuck")]
        pub struct $name { $(#[doc = $help] pub $f: $crate::param_kind!(type $k),)* }
        impl $crate::params::ParamBlock for $name {
            const NAME: &'static str = stringify!($name);
            const FIELDS: &'static [$crate::params::Field] = &[$($crate::params::Field {
                name: stringify!($f),
                kind: $crate::param_kind!(kind $k),
                unit: $unit,
                min: $min,
                max: $max,
                defaults: &[$($crate::param_kind!(value $k $d)),+],
                help: $help,
            }),*];
        }
    };
}

/// Declares what one buffer holds: `slate: Stone[0], honey: Stone[1]`. The number picks the default.
#[macro_export]
macro_rules! param_set {
    ($(#[$m:meta])* $name:ident { $($g:ident: $t:ident[$c:literal]),+ $(,)? }) => {
        $(#[$m])*
        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq, $crate::params::__bytemuck::Pod, $crate::params::__bytemuck::Zeroable)]
        #[bytemuck(crate = "::rendom_shading::params::__bytemuck")]
        pub struct $name { $(pub $g: $t),+ }
        impl $crate::params::ParamSet for $name {
            const NAME: &'static str = stringify!($name);
            const GROUPS: &'static [$crate::params::Group] = &[$($crate::params::Group {
                name: stringify!($g),
                block: <$t as $crate::params::ParamBlock>::NAME,
                fields: <$t as $crate::params::ParamBlock>::FIELDS,
                column: $c,
            }),+];
        }
        impl Default for $name {
            fn default() -> Self { <Self as $crate::params::ParamSet>::defaults() }
        }
    };
}

#[doc(hidden)]
pub use bytemuck as __bytemuck;

param_block! {
    /// A solid stone: slate, honey sandstone, the rock of the island. All sizes are in the metres of the stone itself.
    Stone {
        //                          unit        range            slate               honey               rock
        colour_dark:       colour "linear", 0.0 to 1.0, [[0.018, 0.034, 0.064], [0.360, 0.238, 0.128], [0.020, 0.024, 0.031]], "colour of the darker parts";
        colour_light:      colour "linear", 0.0 to 1.0, [[0.062, 0.115, 0.212], [0.710, 0.515, 0.305], [0.070, 0.082, 0.100]], "colour of the lighter parts";
        tone_spread:      number "share", 0.0 to 1.0, [0.34, 0.32, 0.15], "how much brighter or darker one piece may be than the next";
        warm_spread:      number "share", 0.0 to 0.5, [0.05, 0.08, 0.03], "how much warmer or colder one piece may be than the next";
        mottle:           number "share", 0.0 to 2.0, [0.75, 0.80, 1.1], "strength of the soft clouds of colour";
        mottle_size:      number "m", 0.01 to 20.0, [0.20, 0.17, 0.90], "size of the largest clouds of colour";
        mottle_rough:     number "share", 0.2 to 0.9, [0.62, 0.74, 0.62], "strength of each finer set of clouds against the one before";
        speckle:          number "share", 0.0 to 1.0, [0.30, 0.42, 0.30], "strength of the single grains in the colour";
        speckle_size:     number "m", 0.0005 to 0.5, [0.0040, 0.0060, 0.0090], "size of the single grains";
        hew_size:         number "m", 0.01 to 10.0, [0.140, 0.085, 0.55], "size of the facets left by the chisel or by breaking";
        hew_depth:        number "m", 0.0 to 0.1, [0.0036, 0.0028, 0.016], "how far the facets stand out";
        hew_edge:         number "1", 2.0 to 40.0, [38.0, 14.0, 40.0], "how sharp the facets meet; low is worn";
        hew_flat:         number "1", 1.0 to 8.0, [3.2, 1.2, 1.5], "how much flatter the facets lie along the layers";
        split_share:      number "share", 0.0 to 1.0, [0.27, 0.20, 1.0], "how many pieces are strongly split";
        calm:             number "share", 0.0 to 1.0, [0.45, 0.60, 1.0], "how strongly the other pieces are split against these";
        calm_far:         number "share", 0.0 to 1.0, [0.50, 0.80, 0.80], "how strongly pieces are split when seen from far";
        far:              number "m", 0.0001 to 10.0, [0.020, 0.030, 0.30], "distance where splits soften, measured as pixel width on the stone";
        split_gap:        number "1", 0.0 to 3.0, [0.85, 0.35, 0.8], "depth of a split against the depth of the facets";
        split_dark:       number "share", 0.0 to 1.0, [0.90, 0.40, 0.8], "how dark a split is inside";
        crack:            number "share", 0.0 to 1.0, [0.0, 0.0, 0.0], "0 splits are soft grooves, 1 they are thin dark cracks with a pale broken edge";
        crack_width:      number "m", 0.0002 to 0.05, [0.0022, 0.0018, 0.011], "how far a crack is open at its widest";
        grain_size:       number "m", 0.002 to 10.0, [0.060, 0.050, 0.24], "size of the largest bumps of the rough surface";
        grain_depth:      number "m", 0.0 to 0.1, [0.0030, 0.0047, 0.026], "height of the largest bumps";
        grain_rough:      number "share", 0.2 to 0.8, [0.64, 0.62, 0.64], "height of each finer set of bumps against the one before";
        grain_ridge:      number "share", 0.0 to 1.0, [0.80, 0.45, 0.0], "0 soft bumps, 1 sharp creases";
        layer_size:       number "m", 0.002 to 5.0, [0.019, 0.045, 0.16], "thickness of the layers the stone was laid down in";
        layer_length:     number "1", 1.0 to 40.0, [9.0, 7.0, 6.0], "length of a layer against its thickness";
        layer_depth:      number "m", 0.0 to 0.3, [0.0028, 0.0007, 0.0], "how far one layer stands out over the next";
        layer_colour:      number "share", 0.0 to 1.0, [0.22, 0.20, 0.0], "how much the colour follows the layers";
        layer_tilt:       number "degrees", 0.0 to 90.0, [7.0, 4.0, 16.0], "largest tilt of the layers in one piece";
        pit_size:         number "m", 0.001 to 2.0, [0.020, 0.012, 0.05], "distance between the small holes";
        pit_depth:        number "m", 0.0 to 0.2, [0.0006, 0.0011, 0.003], "depth of the small holes";
        pit_share:        number "share", 0.0 to 1.0, [0.08, 0.14, 0.15], "how many of the places have a hole";
        cavity:           number "share", 0.0 to 1.0, [0.45, 0.45, 0.60], "how dark the low places are";
        wear:             number "share", 0.0 to 2.0, [0.35, 0.18, 0.0], "how much lighter the worn edges are";
        wear_size:        number "m", 0.0005 to 1.0, [0.010, 0.008, 0.05], "width of the worn edges";
        bevel:            number "m", 0.0 to 0.5, [0.006, 0.005, 0.03], "radius of the edges";
        chip_share:       number "share", 0.0 to 1.0, [0.25, 0.20, 0.30], "how many of the twelve edges are chipped";
        chip_size:        number "m", 0.005 to 5.0, [0.085, 0.080, 0.40], "length of one chip";
        chip_depth:       number "m", 0.0 to 0.25, [0.030, 0.030, 0.12], "depth of the chips";
        roughness:        number "share", 0.03 to 1.0, [0.66, 0.86, 0.85], "0.03 is a mirror, 1 is chalk";
        roughness_spread: number "share", 0.0 to 0.5, [0.10, 0.06, 0.12], "how much the roughness changes from place to place";
        chalk:            number "share", 0.0 to 1.0, [0.45, 0.80, 0.60], "how flat and dusty the colour looks from the side";
        mirror:           number "share", 0.0 to 0.2, [0.045, 0.035, 0.040], "how much a dry face mirrors, seen from straight above";
        wet:              number "share", 0.0 to 1.0, [0.90, 0.0, 0.5], "how wet the faces are that look up";
        wet_size:         number "m", 0.01 to 50.0, [0.24, 0.24, 1.5], "size of the wet and dry patches";
        wet_patches:      number "share", 0.0 to 1.0, [0.50, 0.50, 0.60], "0 wet all over, 1 half of it dry";
        wet_from:         number "cosine", -1.0 to 1.0, [0.45, 0.45, 0.45], "steepest slope that stays dry (0 vertical wall, 1 flat top)";
        wet_to:           number "cosine", -1.0 to 1.0, [0.90, 0.90, 0.90], "flattest slope that becomes fully wet (0 vertical wall, 1 flat top)";
        wet_roughness:    number "share", 0.03 to 1.0, [0.24, 0.30, 0.45], "roughness of a wet face";
        wet_dark:         number "share", 0.0 to 1.0, [0.45, 0.35, 0.45], "how much darker a wet face is";
        wet_flat:         number "share", 0.0 to 1.0, [0.35, 0.35, 0.35], "how much the water fills the relief";
    }
}

param_block! {
    /// Black water with fine ripples.
    Water {
        colour:         colour "linear", 0.0 to 1.0, [[0.0010, 0.0018, 0.0028]], "what little comes back out of the depth";
        mirror:        number "share", 0.0 to 0.2, [0.02], "how much it mirrors, seen from straight above";
        dark:          number "share", 0.0 to 0.6, [0.0], "how much darker a reflection is than the thing it shows: 0 as real water, 0.5 black mirror";
        roughness:     number "share", 0.03 to 1.0, [0.035], "roughness between the ripples";
        ripple_size:   number "m", 0.005 to 50.0, [0.16], "length of the longest ripples";
        ripple_height: number "m", 0.0 to 0.05, [0.00055], "height of the ripples";
        ripple_fine:   number "share", 0.0 to 1.0, [0.45], "how steep the finest ripples are against the longest";
        ripple_spread: number "degrees", 0.0 to 180.0, [115.0], "how far the ripples turn away from the wind";
        wind:          number "degrees", -360.0 to 360.0, [70.0], "where the ripples go, from x towards y";
        patch_size:    number "m", 0.05 to 50.0, [1.4], "size of the calm and the ruffled places";
        patches:       number "share", 0.0 to 1.0, [0.6], "how calm the calm places are";
    }
}

param_block! {
    /// A window pane with warm light behind it.
    Pane {
        warmth:       number "kelvin", 1500.0 to 10000.0, [2500.0], "colour of the window light on an untinted pane: 1900 deep amber-orange, 2500 candle gold, 5200 neutral white, 8500 cool blue-white";
        warmth_spread: number "kelvin", 0.0 to 2000.0, [150.0], "how much one window differs from the next";
        glow:         number "1", 0.0 to 25.0, [1.9], "brightness of the pane";
        lit:          number "share", 0.0 to 1.0, [1.0], "how far the windows have lit up: as a track from 0 to 1 they light one after another";
        flare:        number "1", 0.0 to 4.0, [1.5], "how much brighter a window is for the moment in which `lit` reaches it";
        glow_spread:  number "share", 0.0 to 1.0, [0.35], "how much dimmer one window may be than the next";
        dark_share:   number "share", 0.0 to 1.0, [0.10], "how many windows are dark";
        warmth_fall:  number "kelvin", 0.0 to 2000.0, [330.0], "how much redder the pane is far from the flame";
        flame_size:   number "m", 0.01 to 20.0, [0.27], "how far the light of the flame reaches on the pane";
        flame_low:    number "m", -10.0 to 10.0, [0.09], "how far below the middle the flame stands";
        flame_rest:   number "share", 0.0 to 1.0, [0.17], "brightness of the pane far from the flame";
        cloud:        number "share", 0.0 to 1.0, [0.30], "how uneven the light is inside one pane";
        cloud_size:   number "m", 0.01 to 20.0, [0.35], "size of the uneven places";
        mirror:       number "share", 0.0 to 0.2, [0.04], "how much the glass mirrors, seen from straight on";
        roughness:    number "share", 0.03 to 1.0, [0.12], "roughness of the glass";
        wave_size:    number "m", 0.005 to 10.0, [0.09], "size of the waves of old glass";
        wave_depth:   number "m", 0.0 to 0.05, [0.0005], "depth of the waves of old glass";
    }
}

param_block! {
    /// Forged iron, dark and worn.
    Metal {
        colour:            colour "linear", 0.0 to 1.0, [[0.46, 0.43, 0.40]], "colour of the bare metal";
        roughness:        number "share", 0.03 to 1.0, [0.30], "roughness of the bare metal";
        roughness_spread: number "share", 0.0 to 0.5, [0.10], "how much the roughness changes from place to place";
        hammer_size:      number "m", 0.002 to 5.0, [0.045], "size of the marks of the hammer";
        hammer_depth:     number "m", 0.0 to 0.1, [0.0019], "depth of the marks of the hammer";
        hammer_edge:      number "1", 2.0 to 40.0, [5.0], "how sharp the marks meet";
        scale:            number "share", 0.0 to 1.0, [0.45], "how much of it is covered with dark scale";
        scale_size:       number "m", 0.002 to 10.0, [0.055], "size of the patches of scale";
        scale_colour:      colour "linear", 0.0 to 1.0, [[0.020, 0.018, 0.017]], "colour of the scale";
        scale_roughness:  number "share", 0.03 to 1.0, [0.55], "roughness of the scale";
        tone_spread:      number "share", 0.0 to 1.0, [0.12], "how much brighter or darker one piece may be than the next";
    }
}

param_block! {
    /// What happens to the finished picture. Lengths are shares of the picture height.
    Post {
        exposure:      number "stops", -8.0 to 8.0, [0.0], "brighter by one doubling for each stop";
        contrast:      number "1", 0.5 to 3.0, [1.22], "how fast it goes from dark to light";
        middle_in:     number "1", 0.001 to 10.0, [0.18], "scene brightness that appears as middle grey on screen";
        middle_out:    number "1", 0.01 to 0.6, [0.17], "screen brightness of middle grey";
        white:         number "1", 0.5 to 1.0, [0.94], "the brightest the screen ever gets; nothing reaches it";
        saturation:    number "1", 0.0 to 2.0, [0.95], "colour strength: 0 is grey, 1 is natural, 2 is vivid";
        fade_colour:   number "share", 0.0 to 1.0, [0.50], "how much very bright colours pale";
        bloom:         number "share", 0.0 to 1.0, [0.045], "share of the light that spreads";
        bloom_small:   number "height", 0.0005 to 0.2, [0.0035], "width of the inner glow";
        bloom_middle:  number "height", 0.0005 to 0.2, [0.012], "width of the middle glow";
        bloom_wide:    number "height", 0.0005 to 0.2, [0.045], "width of the outer glow";
        bloom_fall:    number "share", 0.0 to 1.0, [0.55], "how strongly the wide outer glow spreads beyond the tight halo";
        grain:         number "share", 0.0 to 0.2, [0.014], "strength of the film grain";
        grain_size:    number "height", 0.0002 to 0.02, [0.0011], "size of the film grain";
        grain_shadow:  number "share", 0.0 to 1.0, [0.45], "grain in the shadows against the grain in the middle tones";
    }
}

param_set! {
    /// Everything a film turns often, in one buffer.
    Look {
        slate: Stone[0],
        honey: Stone[1],
        rock: Stone[2],
        water: Water[0],
        pane: Pane[0],
        metal: Metal[0],
        post: Post[0],
    }
}

/// CPU-only compound knob for overall stone wetness on both walls and upward faces.
/// `0` leaves today's bytes completely unchanged; `0.3` damp, `0.6` rain, `1` streaming.
pub fn soaked_knob() -> rendom_core::Knob {
    rendom_core::Knob {
        name: std::borrow::Cow::Borrowed("soaked"),
        unit: std::borrow::Cow::Borrowed("share"),
        range: rendom_core::Range::Numbers([0.0, 1.0]),
        default: Some(rendom_core::Setting::Number(0.0)),
        see: std::borrow::Cow::Borrowed(
            "overall wetness on walls and tops together: 0 dry default, 0.3 damp, 0.6 rain, 1 streaming",
        ),
        fine: false,
    }
}

/// Fine stone parameters controlled by the compound [`apply_soaked`] knob.
/// When an author sets `soaked` by hand on a preset (such as `dry_slate`), preset-supplied values
/// for these fields yield to `soaked`, while fine values written by hand still win over `soaked`.
pub const SOAKED_FIELDS: &[&str] = &[
    "wet",
    "wet_from",
    "wet_to",
    "wet_patches",
    "wet_size",
    "wet_roughness",
    "wet_dark",
    "wet_flat",
    "roughness",
    "chalk",
    "mirror",
];

/// Applies the compound `soaked` knob (`0..=1`) on CPU to a [`Stone`] parameter block without
/// changing any GPU struct or shader. `amount == 0.0` is an exact no-op (identical bytes).
/// `column` selects the material's defaults (`0` = slate, `2` = rock).
pub fn apply_soaked(stone: &mut Stone, column: usize, amount: f32) -> Result<(), Error> {
    if !(0.0..=1.0).contains(&amount) {
        return Err(Error::new(
            Failure::Refused,
            "param.outside_range",
            format!(
                "soaked is {amount}, allowed is 0 to 1 (share): overall wetness on walls and tops together: 0 dry default, 0.3 damp, 0.6 rain, 1 streaming"
            ),
            "Give soaked a value from 0 to 1; the default is 0.",
        ));
    }
    if amount == 0.0 {
        return Ok(());
    }

    #[derive(Clone, Copy)]
    struct Knot {
        wet: f32,
        wet_from: f32,
        wet_to: f32,
        wet_patches: f32,
        wet_size: f32,
        wet_roughness: f32,
        wet_dark: f32,
        wet_flat: f32,
        roughness: f32,
        chalk: f32,
        mirror: f32,
    }

    // 5 evenly spaced knots at s = 0.00, 0.25, 0.50, 0.75, 1.00.
    // Knot 0 equals the exact Stone defaults; s = 0.60 sits between knots 2 and 3 (calibrated
    // from trial v4_wet_gold with higher wet_flat and calmer wet_roughness so the wall foot does
    // not sparkle).
    const SLATE_KNOTS: [Knot; 5] = [
        Knot {
            wet: 0.90,
            wet_from: 0.45,
            wet_to: 0.90,
            wet_patches: 0.50,
            wet_size: 0.24,
            wet_roughness: 0.24,
            wet_dark: 0.45,
            wet_flat: 0.35,
            roughness: 0.66,
            chalk: 0.45,
            mirror: 0.045,
        },
        Knot {
            wet: 0.94,
            wet_from: -0.22,
            wet_to: 0.55,
            wet_patches: 0.50,
            wet_size: 0.50,
            wet_roughness: 0.24,
            wet_dark: 0.48,
            wet_flat: 0.48,
            roughness: 0.54,
            chalk: 0.34,
            mirror: 0.048,
        },
        Knot {
            wet: 0.98,
            wet_from: -0.38,
            wet_to: 0.28,
            wet_patches: 0.40,
            wet_size: 0.70,
            wet_roughness: 0.20,
            wet_dark: 0.54,
            wet_flat: 0.62,
            roughness: 0.43,
            chalk: 0.22,
            mirror: 0.053,
        },
        Knot {
            wet: 1.00,
            wet_from: -0.55,
            wet_to: 0.06,
            wet_patches: 0.28,
            wet_size: 0.90,
            wet_roughness: 0.15,
            wet_dark: 0.62,
            wet_flat: 0.76,
            roughness: 0.32,
            chalk: 0.12,
            mirror: 0.060,
        },
        Knot {
            wet: 1.00,
            wet_from: -0.85,
            wet_to: -0.15,
            wet_patches: 0.12,
            wet_size: 1.15,
            wet_roughness: 0.10,
            wet_dark: 0.70,
            wet_flat: 0.88,
            roughness: 0.20,
            chalk: 0.04,
            mirror: 0.068,
        },
    ];
    const ROCK_KNOTS: [Knot; 5] = [
        Knot {
            wet: 0.50,
            wet_from: 0.45,
            wet_to: 0.90,
            wet_patches: 0.60,
            wet_size: 1.50,
            wet_roughness: 0.45,
            wet_dark: 0.45,
            wet_flat: 0.35,
            roughness: 0.85,
            chalk: 0.60,
            mirror: 0.040,
        },
        Knot {
            wet: 0.72,
            wet_from: -0.18,
            wet_to: 0.58,
            wet_patches: 0.54,
            wet_size: 1.50,
            wet_roughness: 0.32,
            wet_dark: 0.50,
            wet_flat: 0.48,
            roughness: 0.68,
            chalk: 0.44,
            mirror: 0.045,
        },
        Knot {
            wet: 0.88,
            wet_from: -0.34,
            wet_to: 0.30,
            wet_patches: 0.42,
            wet_size: 1.50,
            wet_roughness: 0.22,
            wet_dark: 0.56,
            wet_flat: 0.60,
            roughness: 0.52,
            chalk: 0.28,
            mirror: 0.052,
        },
        Knot {
            wet: 0.96,
            wet_from: -0.52,
            wet_to: 0.10,
            wet_patches: 0.28,
            wet_size: 1.50,
            wet_roughness: 0.15,
            wet_dark: 0.64,
            wet_flat: 0.74,
            roughness: 0.36,
            chalk: 0.14,
            mirror: 0.060,
        },
        Knot {
            wet: 1.00,
            wet_from: -0.80,
            wet_to: -0.15,
            wet_patches: 0.12,
            wet_size: 1.50,
            wet_roughness: 0.09,
            wet_dark: 0.72,
            wet_flat: 0.86,
            roughness: 0.22,
            chalk: 0.04,
            mirror: 0.070,
        },
    ];

    let knots = if column == 2 {
        &ROCK_KNOTS
    } else {
        &SLATE_KNOTS
    };
    let scaled = (amount * 4.0).clamp(0.0, 4.0);
    let idx = (scaled.floor() as usize).min(3);
    let t = scaled - idx as f32;
    let a = knots[idx];
    let b = knots[idx + 1];
    let lerp = |x: f32, y: f32| x + (y - x) * t;

    stone.wet = lerp(a.wet, b.wet);
    stone.wet_from = lerp(a.wet_from, b.wet_from);
    stone.wet_to = lerp(a.wet_to, b.wet_to);
    stone.wet_patches = lerp(a.wet_patches, b.wet_patches);
    stone.wet_size = lerp(a.wet_size, b.wet_size);
    stone.wet_roughness = lerp(a.wet_roughness, b.wet_roughness);
    stone.wet_dark = lerp(a.wet_dark, b.wet_dark);
    stone.wet_flat = lerp(a.wet_flat, b.wet_flat);
    stone.roughness = lerp(a.roughness, b.roughness);
    stone.chalk = lerp(a.chalk, b.chalk);
    stone.mirror = lerp(a.mirror, b.mirror);
    Ok(())
}
