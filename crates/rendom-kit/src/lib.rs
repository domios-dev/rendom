//! Shapes by name: a tower, a rock, an arch. A scene names one and gives it values, and needs no shader of its own.
//!
//! ```
//! use rendom_core::Name;
//! use rendom_kit::{Shape, shapes};
//! let tower = Shape::find("round_tower").unwrap();
//! let set = [(Name::new("taper").unwrap(), 0.2)].into();
//! let values = tower.values_of(&set).unwrap();                          // the others have their default
//! let inside = tower.distance([0.0, 0.0, 0.0], [8.0, 8.0, 20.0], 7, &values);
//! assert!(inside.unwrap() < 0.0 && shapes().len() == 5);
//! ```
//!
//! - **A shape** is a function `float round_tower(float3 place, RoundTowerIn my)` in a file of this name. `place` is in
//!   metres from the middle of the box; `my` holds `size`, the full size of the box, `seed`, and the values by name.
//! - **It promises** metres to its surface, below 0 inside, and never more than the truth. A shape that changes by at most
//!   one metre for each metre of way keeps the promise; `parts.slang` has parts to build it from.
//! - **A film** declares shapes of its own in the same form ([`Shape`], `film.shapes`).

mod plain;

use rendom_core::math::Vec3;
use rendom_core::{Error, Failure, Knob, Name, Range, Setting};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// A kind of shape: what it is called, what it can be asked for, and where its function stands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    /// Its name and that of its function: `round_tower`.
    pub name: Name,
    /// What it is, in a few words.
    pub about: Cow<'static, str>,
    /// Of a film: its Slang file, relative to the scene. `None`: a shape of the engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Its values, each one number.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<Knob>,
    /// Layers of numbers it reads, by name: `my.sheet.at(uv)`. A scene gives the file of each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<Name>,
}

type Plain = fn(Vec3, Vec3, u32, &[f32]) -> f32;

struct Own {
    name: &'static str,
    about: &'static str,
    values: &'static [Knob],
    text: &'static str,
    plain: Plain,
}

macro_rules! own {
    ($name:literal, $about:literal, $plain:path, [$($knob:expr),* $(,)?]) => {
        Own {
            name: $name,
            about: $about,
            values: { const VALUES: &[Knob] = &[$($knob),*]; VALUES },
            text: include_str!(concat!("../slang/rendom/kit/", $name, ".slang")),
            plain: $plain,
        }
    };
}

static OWN: [Own; 5] = [
    own!(
        "round_tower",
        "a round tower whose crown juts out, with battlements",
        plain::round_tower,
        [
            Knob::number("taper", "share", [0.0, 0.6], 0.1, "how much narrower it is at the top"),
            Knob::number("crown", "share", [0.0, 0.4], 0.14, "how far the crown juts out over the wall"),
            Knob::number("crenels", "", [0.0, 32.0], 12.0, "gaps in the wall on top; 0 is a flat top"),
        ]
    ),
    own!(
        "rock",
        "hard rock with a few large faces: a boulder, a cliff or a needle, as its box is",
        plain::rock,
        [
            Knob::number("sharp", "share", [0.0, 1.0], 0.45, "how pointed it grows: 0 a block, 1 a needle"),
            Knob::number("faces", "", [5.0, 24.0], 11.0, "few are large and quiet, many make it broken"),
            Knob::number("parts", "", [1.0, 5.0], 1.0, "bodies that lean on each other"),
            Knob::number("soft", "share", [0.0, 1.0], 0.12, "how far wind and water have rounded the edges"),
            Knob::number("ledges", "share", [0.0, 1.0], 0.0, "level beds that stand out and step back"),
        ]
    ),
    own!(
        "arch",
        "a wall with an arched way through it",
        plain::arch,
        [
            Knob::number("opening", "share", [0.1, 0.9], 0.6, "width of the way, of the whole width"),
            Knob::number("height", "share", [0.2, 0.95], 0.75, "height of the way, of the whole height"),
            Knob::number("pointed", "share", [0.0, 1.5], 0.0, "0 is round, 1 a steep point"),
            Knob::number("frame", "share", [0.0, 0.5], 0.15, "width of the frame that stands out around it"),
        ]
    ),
    own!(
        "column",
        "a round column between a square foot and a square head",
        plain::column,
        [
            Knob::number("taper", "share", [0.0, 0.4], 0.12, "how much narrower the shaft is at the top"),
            Knob::number("flutes", "", [0.0, 32.0], 20.0, "furrows along the shaft"),
            Knob::number("deep", "share", [0.0, 1.0], 0.6, "how deep they are: 1 is half round"),
        ]
    ),
    own!(
        "dome",
        "a dome on a low round wall; flat, round or pointed as its box is high",
        plain::dome,
        [
            Knob::number("drum", "share", [0.0, 0.7], 0.2, "height of the wall under it, of the whole height"),
            Knob::number("ribs", "", [0.0, 24.0], 8.0, "ribs that run up to its top"),
            Knob::number("rib", "share", [0.0, 1.0], 0.5, "how far they stand out"),
        ]
    ),
];

/// All shapes of the engine.
pub fn shapes() -> Vec<Shape> {
    OWN.iter().map(Shape::of).collect()
}

/// Every Slang file of this crate: the name for `#include`, and the text.
pub fn slang_files() -> Vec<(String, &'static str)> {
    let own = OWN.iter().map(|own| (own.name, own.text));
    let parts = include_str!("../slang/rendom/kit/parts.slang");
    let numbers = include_str!("../slang/rendom/kit/numbers.slang");
    own.chain([("parts", parts), ("numbers", numbers)])
        .map(|(name, text)| (format!("rendom/kit/{name}.slang"), text))
        .collect()
}

impl Shape {
    fn of(own: &Own) -> Self {
        Self {
            name: Name::new(own.name).expect("a name of our own"),
            about: own.about.into(),
            file: None,
            values: own.values.to_vec(),
            layers: Vec::new(),
        }
    }

    /// A shape of the engine by its name.
    pub fn find(name: &str) -> Option<Self> {
        OWN.iter().find(|own| own.name == name).map(Self::of)
    }

    /// The numbers its function gets, in the order of [`Shape::values`]: those of `set`, else the defaults. All that is
    /// wrong with `set` at once.
    pub fn values_of(&self, set: &BTreeMap<Name, f32>) -> Result<Vec<f32>, Error> {
        let mut errors = Vec::new();
        let known = |name: &Name| self.values.iter().any(|knob| knob.name == name.as_str());
        for name in set.keys().filter(|name| !known(name)) {
            let names: Vec<&str> = self.values.iter().map(|knob| &*knob.name).collect();
            errors.push(Error::new(
                Failure::Refused,
                "knob.unknown",
                format!("the shape \"{}\" has no value \"{name}\"", self.name),
                format!("it has {}", names.join(", ")),
            ));
        }
        let mut values = Vec::new();
        for knob in &self.values {
            let given = set.iter().find(|(name, _)| name.as_str() == knob.name);
            match knob.setting(given.map(|(_, value)| Setting::Number(*value))) {
                Ok(Setting::Number(value)) => values.push(value),
                // `check` refuses such a knob before
                Ok(_) => values.push(0.0),
                Err(error) => errors.push(error),
            }
        }
        Error::all(errors).map_or(Ok(values), Err)
    }

    /// Everything that is wrong with the declaration itself, for the shapes of a film.
    pub fn check(&self) -> Vec<Error> {
        let mut errors: Vec<Error> = self.values.iter().flat_map(Knob::check).collect();
        let mut wrong = |code: &str, message: String, next: &str| {
            errors.push(Error::new(Failure::Refused, code, message, next));
        };
        for knob in &self.values {
            let number = matches!(knob.default, Some(Setting::Number(_)))
                && matches!(knob.range, Range::Numbers(_));
            if !number || Name::new(&knob.name).is_err() || ["size", "seed"].contains(&&*knob.name) {
                wrong(
                    "shape.value",
                    format!("the value \"{}\" of the shape \"{}\" is no number with a range and a default, or its name is taken", knob.name, self.name),
                    "write \"range\": [0, 1] and \"default\": 0.5; size and seed are there already",
                );
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let taken = ["size", "seed"].contains(&layer.as_str())
                || self.values.iter().any(|knob| knob.name == layer.as_str())
                || self.layers[..i].contains(layer);
            if taken || layer.as_str().contains('.') {
                wrong(
                    "shape.layer",
                    format!("the layer \"{layer}\" of the shape \"{}\" has a name that is taken, or one with a dot", self.name),
                    "give each layer a name of its own that is no value; size and seed are there already",
                );
            }
        }
        if self.file.is_some() && Self::find(self.name.as_str()).is_some() {
            wrong(
                "shape.name",
                format!("the engine has a shape \"{}\" already", self.name),
                "give the shape of the film another name",
            );
        }
        errors
    }

    /// `RoundTowerIn`: the type of its function's second argument.
    pub fn slang_type(&self) -> String {
        let words = self.name.as_str().split('_');
        let words = words.map(|word| {
            let (first, rest) = word.split_at(word.len().min(1));
            first.to_uppercase() + rest
        });
        words.collect::<String>() + "In"
    }

    /// That type in Slang. Its fields lie one behind the other, and after `size` and `seed` come the values, then
    /// the layers.
    pub fn slang_struct(&self) -> String {
        let values = self.values.iter().map(|knob| format!(" float {};", knob.name));
        let values: String = values.collect();
        let layers = self.layers.iter().map(|layer| format!(" Numbers {layer};"));
        let layers: String = layers.collect();
        format!("struct {} {{ float3 size; uint seed;{values}{layers} }};\n", self.slang_type())
    }

    /// Metres to its surface on the processor: `place` from the middle of its box, `values` from [`Shape::values_of`].
    /// `None` for a shape of a film, which only the card can calculate.
    pub fn distance(&self, place: Vec3, size: Vec3, seed: u32, values: &[f32]) -> Option<f32> {
        let own = OWN.iter().find(|own| own.name == self.name.as_str() && self.file.is_none())?;
        Some((own.plain)(place, size, seed, values))
    }
}
