//! What stands under `parts`: objects with relations among them, and knobs.

use crate::measure::{Measure, number};
use crate::{Entry, entries, name_of, refused, unknown};
use rendom_core::{Error, Knob, Name, Setting};
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

/// Words for what `size` says at the object. A knob with such a name would be a second place.
const MEASURES: [&str; 8] = ["size", "self", "width", "depth", "height", "x", "y", "z"];

/// Keys that place an object.
pub(crate) const PLACE: [&str; 12] = [
    "at", "on", "lift", "left_of", "right_of", "front_of", "behind", "gap", "align", "inside",
    "screen", "aside",
];

/// The knob that each copy sets by itself.
pub(crate) const SEED: &str = "seed";

/// A thing that can be used many times.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// Its name under `parts`.
    pub name: String,
    /// What an object may set in `with`.
    pub knobs: Vec<Knob>,
    /// Its members as they are written.
    pub objects: Vec<Map<String, Value>>,
}

/// Reads and checks all parts of a scene. All mistakes come at once.
pub fn read_parts(scene: &Value) -> Result<BTreeMap<String, Part>, Error> {
    let Some(value) = scene.get("parts") else {
        return Ok(BTreeMap::new());
    };
    let Some(map) = value.as_object() else {
        return Err(refused(
            "scene.invalid_value",
            "\"parts\" is not an object",
            "write \"parts\": {\"tower\": {\"with\": {...}, \"objects\": [...]}}",
        ));
    };
    let mut errors = Vec::new();
    let mut parts = BTreeMap::new();
    for (name, value) in map {
        let part = Part::read(name, value, &mut errors);
        parts.insert(name.clone(), part);
    }
    Error::all(errors).map_or(Ok(parts), Err)
}

/// A name that may stand before or after a stroke.
fn is_word(name: &str) -> bool {
    Name::new(name).is_ok() && !name.contains(['.', '/'])
}

/// Refuses a knob that says what the size or the relations of the object say.
fn second_place(part: &str, knob: &str) -> Option<Error> {
    if MEASURES.contains(&knob) {
        return Some(refused(
            "size.twice",
            format!(
                "\"{knob}\" of part \"{part}\" is fixed by \"size\" at the object and by \"with\"; remove one"
            ),
            "give the measure in \"size\" at the object, and write it as \"self\" in the part",
        ));
    }
    (PLACE.contains(&knob) || knob == "yaw").then(|| {
        refused(
            "place.twice",
            format!("\"{knob}\" of part \"{part}\" is fixed by the object that uses it and by \"with\"; remove one"),
            format!("write \"{knob}\" at the object, beside \"part\""),
        )
    })
}

/// All knobs `$name` that a member mentions.
fn mentioned(member: &Entry) -> BTreeSet<String> {
    fn look(value: &Value, found: &mut BTreeSet<String>) {
        match value {
            Value::String(text) => {
                found.extend(text.strip_prefix('$').map(str::to_owned));
            }
            Value::Array(list) => list.iter().for_each(|v| look(v, found)),
            Value::Object(map) => map.values().for_each(|v| look(v, found)),
            _ => {}
        }
    }
    let mut found = BTreeSet::new();
    for (key, value) in member {
        if key != "size" {
            look(value, &mut found);
            continue;
        }
        for one in value.as_array().into_iter().flatten() {
            // What is wrong with a measure is said when it is used.
            let _ = Measure::read(one, |name| {
                found.insert(name.to_owned());
                Ok(0.0)
            });
        }
    }
    found
}

/// A setting as a scene text holds it. Its 32 bits become the shortest number that reads back.
pub(crate) fn written(setting: &Setting) -> Value {
    let one = |x: f32| number(x.to_string().parse().expect("a number reads back"));
    match setting {
        Setting::Number(x) => one(*x),
        Setting::Three(v) => v.iter().map(|x| one(*x)).collect(),
        Setting::Word(word) => Value::from(word.as_ref()),
    }
}

impl Part {
    fn read(name: &str, value: &Value, errors: &mut Vec<Error>) -> Self {
        let mut part = Self {
            name: name.to_owned(),
            knobs: Vec::new(),
            objects: entries(value, "objects").cloned().collect(),
        };
        if !is_word(name) {
            errors.push(refused(
                "name.invalid",
                format!("\"{name}\" is not a name of a part"),
                "use a-z, 0-9 and _, and start with a letter",
            ));
        }
        for key in value.as_object().into_iter().flat_map(Map::keys) {
            if key != "with" && key != "objects" {
                errors.push(refused(
                    "scene.unknown_key",
                    format!("unknown field `{key}` in part \"{name}\"; allowed: with, objects"),
                    "size and relations belong to the object that uses the part",
                ));
            }
        }
        let knobs = value.get("with").and_then(Value::as_object);
        for (knob, value) in knobs.into_iter().flatten() {
            match part.read_knob(knob, value) {
                Ok(knob) => part.knobs.push(knob),
                Err(error) => errors.push(error),
            }
        }
        part.check_members(errors);
        part
    }

    fn read_knob(&self, name: &str, value: &Value) -> Result<Knob, Error> {
        if let Some(error) = second_place(&self.name, name) {
            return Err(error);
        }
        let wrong = |what: String| {
            refused(
                "knob.invalid",
                format!("the knob \"{name}\" of part \"{}\" {what}", self.name),
                format!(
                    "write \"{name}\": {{\"unit\": \"m\", \"range\": [3, 12], \"default\": 7, \"see\": \"what one sees\"}}"
                ),
            )
        };
        if !is_word(name) {
            return Err(wrong("has no name of a-z, 0-9 and _".into()));
        }
        let Some(map) = value.as_object() else {
            return Err(wrong("has no range and no sentence".into()));
        };
        let mut map = map.clone();
        map.insert("name".into(), name.into());
        let knob: Knob = serde_json::from_value(Value::Object(map))
            .map_err(|error| wrong(format!("cannot be read: {error}")))?;
        if let Some(error) = Error::all(knob.check()) {
            return Err(error);
        }
        if knob.default.is_none() {
            return Err(wrong("has no default".into()));
        }
        Ok(knob)
    }

    fn check_members(&self, errors: &mut Vec<Error>) {
        let part = &self.name;
        let mut names = BTreeSet::new();
        let mut used = BTreeSet::new();
        if self.objects.is_empty() {
            errors.push(refused(
                "part.empty",
                format!("part \"{part}\" has no objects"),
                "write at least one object under \"objects\"",
            ));
            return;
        }
        for member in &self.objects {
            let name = name_of(member);
            if !is_word(name) || name == "self" {
                errors.push(refused(
                    "part.member_name",
                    format!("\"{name}\" is not a name of a member of part \"{part}\""),
                    "use a-z, 0-9 and _, start with a letter, and leave \"self\" to the whole",
                ));
            }
            if !names.insert(name) {
                errors.push(refused(
                    "scene.duplicate_name",
                    format!("\"{name}\" is used twice in part \"{part}\""),
                    "give each member its own name",
                ));
            }
            for key in ["part", "with", "repeat"] {
                if member.contains_key(key) {
                    errors.push(refused(
                        "part.nested",
                        format!("member \"{name}\" of part \"{part}\" has \"{key}\"; there are no parts or repeats inside parts"),
                        "write its objects out in the part, or use the part or repeat in the scene",
                    ));
                }
            }
            if member.contains_key("screen") {
                errors.push(refused(
                    "part.screen",
                    format!("member \"{name}\" of part \"{part}\" is placed by the screen"),
                    "write \"screen\" at the object that uses the part",
                ));
            }
            used.extend(mentioned(member));
        }
        for knob in &self.knobs {
            if !used.contains(knob.name.as_ref()) {
                errors.push(refused(
                    "part.idle_knob",
                    format!(
                        "the knob \"{}\" of part \"{part}\" turns nothing",
                        knob.name
                    ),
                    format!("write \"${}\" in a member, or remove the knob", knob.name),
                ));
            }
        }
        for name in used {
            if !self.knobs.iter().any(|knob| knob.name == name) {
                errors.push(self.no_knob(&name));
            }
        }
        // Without "self" on an axis the numbers of the part would say a measure of the whole.
        for (axis, word) in ["width", "depth", "height"].iter().enumerate() {
            let own = |member: &Entry| {
                let size = member.get("size")?.get(axis)?;
                let size = Measure::read(size, |_| Ok(0.0)).ok()?;
                (size.of? == "self").then_some(())
            };
            if !self.objects.iter().any(|member| own(member).is_some()) {
                let (i, measure) = self.from_self(axis);
                errors.push(refused(
                    "size.twice",
                    format!(
                        "the {word} of part \"{part}\" stands in numbers at its members, but only \"size\" at the object that uses a part says how large it is; no member takes its {word} from there"
                    ),
                    format!(
                        "rendom scene set parts.{part}.objects.{i}.size.{axis} {measure} --dry-run gives that {word} to member \"{}\"; the metres of the whole stand in \"size\" at the object",
                        name_of(&self.objects[i])
                    ),
                ));
            }
        }
    }

    /// Which member should take the measure of the whole on an axis on which all have numbers, and how it is written
    /// if the others stay: the largest one, in height less what stands on it and what it stands on.
    fn from_self(&self, axis: usize) -> (usize, String) {
        let size = |member: &Entry| {
            member
                .get("size")
                .and_then(|size| size.get(axis))
                .cloned()
                .unwrap_or_default()
        };
        let metres = |i: usize| size(&self.objects[i]).as_f64().unwrap_or(0.0);
        let largest = (0..self.objects.len())
            .rev()
            .max_by(|a, b| metres(*a).total_cmp(&metres(*b)))
            .unwrap_or(0);
        let mut measure = "self".to_owned();
        if axis == 2 {
            let on = |i: usize| {
                let below = self.objects[i].get("on")?.as_str()?;
                self.objects
                    .iter()
                    .position(|member| name_of(member) == below)
            };
            let mut stack = vec![largest];
            let mut i = largest;
            while let Some(below) = on(i).filter(|below| !stack.contains(below)) {
                stack.push(below);
                i = below;
            }
            i = largest;
            while let Some(above) = (0..self.objects.len())
                .find(|above| on(*above) == Some(i) && !stack.contains(above))
            {
                stack.push(above);
                i = above;
            }
            for other in &stack[1..] {
                match size(&self.objects[*other]) {
                    Value::String(text)
                        if text.starts_with('$') && !text.contains(['+', '-', '/', '*']) =>
                    {
                        measure += &format!("-{text}");
                    }
                    Value::Number(metres) => measure += &format!("-{metres}"),
                    _ => {}
                }
            }
            if measure.contains('$') {
                // A shell would put something else in its place.
                measure = format!("'{measure}'");
            }
        }
        (largest, measure)
    }

    fn no_knob(&self, name: &str) -> Error {
        let known = self.knobs.iter().map(|knob| knob.name.as_ref());
        let next = match self.knobs.is_empty() {
            true => format!("part \"{}\" has no knobs", self.name),
            false => format!(
                "take a knob of part \"{}\", or declare it there under \"with\"",
                self.name
            ),
        };
        unknown("knob", name, known, next)
    }

    /// The value of every knob for one copy with this name.
    pub(crate) fn settings(
        &self,
        copy: &str,
        with: Option<&Value>,
    ) -> Result<BTreeMap<String, Value>, Error> {
        let empty = Map::new();
        let with = match with {
            None => &empty,
            Some(with) => with.as_object().ok_or_else(|| {
                refused(
                    "scene.invalid_value",
                    format!("\"with\" of \"{copy}\" is not an object"),
                    "write \"with\": {\"roof\": 5}",
                )
            })?,
        };
        let mut errors = Vec::new();
        for name in with.keys() {
            if !self.knobs.iter().any(|knob| knob.name == *name) {
                errors.push(second_place(&self.name, name).unwrap_or_else(|| self.no_knob(name)));
            }
        }
        let mut settings = BTreeMap::new();
        for knob in &self.knobs {
            let given = with.get(knob.name.as_ref()).map(|value| {
                // A value of a wrong kind is written out, so that the knob can refuse it.
                serde_json::from_value(value.clone())
                    .unwrap_or_else(|_| Setting::Word(Cow::Owned(value.to_string())))
            });
            let given = match given {
                None if knob.name == SEED => own_seed(copy, knob),
                given => given,
            };
            match knob.setting(given) {
                Ok(setting) => {
                    settings.insert(knob.name.to_string(), written(&setting));
                }
                Err(mut error) => {
                    error.message = format!("{copy}: {}", error.message);
                    errors.push(error);
                }
            }
        }
        Error::all(errors).map_or(Ok(settings), Err)
    }
}

/// A whole number in the range of the knob that depends on the name alone.
pub(crate) fn own_seed(copy: &str, knob: &Knob) -> Option<Setting> {
    let rendom_core::Range::Numbers([low, high]) = knob.range else {
        return None;
    };
    // Above this a number of 32 bits skips whole numbers.
    let (low, high) = (low.ceil().max(0.0) as u32, high.min(16_777_216.0) as u32);
    let id = Name::new(copy).ok()?.object_id().0;
    let seed = low + id % high.checked_sub(low)?.saturating_add(1);
    Some(Setting::Number(seed as f32))
}

/// Puts the values of the knobs where `$name` stands. Sizes are read by [`Measure`].
pub(crate) fn turn_knobs(value: &mut Value, settings: &BTreeMap<String, Value>) {
    match value {
        Value::String(text) => {
            if let Some(setting) = text.strip_prefix('$').and_then(|name| settings.get(name)) {
                *value = setting.clone();
            }
        }
        Value::Array(list) => list.iter_mut().for_each(|v| turn_knobs(v, settings)),
        Value::Object(map) => map.values_mut().for_each(|v| turn_knobs(v, settings)),
        _ => {}
    }
}
