//! The one form for every value an author may turn: of materials, operators, lights and brushes.
//!
//! ```
//! use rendom_core::{Knob, Setting};
//! const WET: Knob = Knob::number("wet", "share", [0.0, 1.0], 0.2, "darker and shinier, as after rain");
//! const EDGE: Knob = Knob::number("edge", "m", [0.0, 0.1], 0.01, "a worn rim of this width").fine();
//! assert_eq!(WET.setting(None), Ok(Setting::Number(0.2)));
//! let error = WET.setting(Some(Setting::Number(3.0))).unwrap_err();
//! assert_eq!(error.message, "\"wet\" is 3, allowed is 0 to 1 share");
//! ```

use crate::error::{Error, Failure};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fmt;

/// A value of a knob.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Setting {
    /// One number.
    Number(f32),
    /// Three numbers: a colour (linear red, green, blue), or metres in x, y and z.
    Three([f32; 3]),
    /// One of the words of [`Range::Words`].
    Word(Cow<'static, str>),
}

/// What a knob allows.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Range {
    /// From the first to the second number, both allowed. Of three numbers each one.
    Numbers([f32; 2]),
    /// One of these words.
    Words(Cow<'static, [Cow<'static, str>]>),
    /// Nothing a table could say, such as a moment of the film. In a text it is left out.
    #[default]
    Open,
}

/// One value an author may turn. All that a list, an error or a sheet says about it stands here
/// and nowhere else.
///
/// At most about seven knobs of a thing come first; the others are `fine`. The whole range gives a
/// usable picture, and equal steps look like equal steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Knob {
    /// What one sees, not how it is calculated: `wet`, `edge`, `spread`.
    pub name: Cow<'static, str>,
    /// `m`, `s`, `share`, `degrees`; empty for a plain number or a word.
    #[serde(default, skip_serializing_if = "str::is_empty")]
    pub unit: Cow<'static, str>,
    /// What is allowed.
    #[serde(default, skip_serializing_if = "Range::is_open")]
    pub range: Range,
    /// The value when nobody gives one. `None`: it must be given, because no value fits all films.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Setting>,
    /// One sentence that says what one sees when it is turned.
    pub see: Cow<'static, str>,
    /// Fine tuning, listed after the knobs that matter.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fine: bool,
}

impl Range {
    fn is_open(&self) -> bool {
        *self == Self::Open
    }
}

impl fmt::Display for Setting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(x) => write!(f, "{x}"),
            Self::Three([x, y, z]) => write!(f, "[{x}, {y}, {z}]"),
            Self::Word(word) => f.write_str(word),
        }
    }
}

impl Knob {
    const fn new(
        name: &'static str,
        unit: &'static str,
        range: Range,
        default: Option<Setting>,
        see: &'static str,
    ) -> Self {
        Self {
            name: Cow::Borrowed(name),
            unit: Cow::Borrowed(unit),
            range,
            default,
            see: Cow::Borrowed(see),
            fine: false,
        }
    }

    /// A knob for one number.
    pub const fn number(
        name: &'static str,
        unit: &'static str,
        range: [f32; 2],
        default: f32,
        see: &'static str,
    ) -> Self {
        let default = Some(Setting::Number(default));
        Self::new(name, unit, Range::Numbers(range), default, see)
    }

    /// A knob for three numbers, each within the range.
    pub const fn three(
        name: &'static str,
        unit: &'static str,
        range: [f32; 2],
        default: [f32; 3],
        see: &'static str,
    ) -> Self {
        let default = Some(Setting::Three(default));
        Self::new(name, unit, Range::Numbers(range), default, see)
    }

    /// A knob for one of several words.
    pub const fn word(
        name: &'static str,
        words: &'static [Cow<'static, str>],
        default: &'static str,
        see: &'static str,
    ) -> Self {
        let default = Some(Setting::Word(Cow::Borrowed(default)));
        Self::new(name, "", Range::Words(Cow::Borrowed(words)), default, see)
    }

    /// A moment of the film. It has no default: it must be given.
    pub const fn moment(name: &'static str, see: &'static str) -> Self {
        Self::new(name, "a strike or seconds", Range::Open, None, see)
    }

    /// The same as fine tuning.
    pub const fn fine(mut self) -> Self {
        self.fine = true;
        self
    }

    /// What is allowed, in words: `0.02 to 60 s`, `x, y or z`.
    pub fn allowed(&self) -> String {
        match &self.range {
            Range::Numbers([low, high]) => format!("{low} to {high} {}", self.unit)
                .trim_end()
                .to_owned(),
            Range::Words(words) => match words.split_last() {
                Some((last, [])) => last.to_string(),
                Some((last, others)) => format!("{} or {last}", others.join(", ")),
                None => "nothing".into(),
            },
            Range::Open if self.unit.is_empty() => "any number".into(),
            Range::Open => self.unit.to_string(),
        }
    }

    /// The value to take for what was given: itself if it is allowed, the default if there is
    /// none. Everything else is refused with the range.
    pub fn setting(&self, given: Option<Setting>) -> Result<Setting, Error> {
        let Some(value) = given.or_else(|| self.default.clone()) else {
            return Err(self.refused(format!("\"{}\" is missing", self.name)));
        };
        if self.allows(&value) {
            Ok(value)
        } else {
            let (name, allowed) = (&self.name, self.allowed());
            Err(self.refused(format!("\"{name}\" is {value}, allowed is {allowed}")))
        }
    }

    fn allows(&self, value: &Setting) -> bool {
        // Number and three numbers are not the same thing, though both lie in a range.
        let same =
            |default: &Setting| std::mem::discriminant(default) == std::mem::discriminant(value);
        let fits = match (&self.range, value) {
            (Range::Numbers([low, high]), Setting::Number(x)) => (low..=high).contains(&x),
            (Range::Numbers([low, high]), Setting::Three(v)) => {
                v.iter().all(|x| (low..=high).contains(&x))
            }
            (Range::Words(words), Setting::Word(word)) => words.contains(word),
            (Range::Open, Setting::Number(x)) => x.is_finite(),
            (Range::Open, Setting::Three(v)) => v.iter().all(|x| x.is_finite()),
            _ => false,
        };
        fits && self.default.as_ref().is_none_or(same)
    }

    fn refused(&self, message: String) -> Error {
        let default = match &self.default {
            Some(value) => format!("; left out it is {value}"),
            None => String::new(),
        };
        let next = format!(
            "give \"{}\" {}{default}. What one sees: {}",
            self.name,
            self.allowed(),
            self.see
        );
        Error::new(Failure::Refused, "knob.outside", message, next)
    }

    /// Everything that is wrong with the knob itself, for those that a film declares.
    pub fn check(&self) -> Vec<Error> {
        let mut errors = Vec::new();
        let mut wrong = |what: &str, next: &str| {
            let message = format!("the knob \"{}\" {what}", self.name);
            errors.push(Error::new(Failure::Refused, "knob.invalid", message, next));
        };
        if self.see.trim().is_empty() {
            wrong(
                "does not say what one sees",
                "write one sentence under \"see\"",
            );
        }
        let empty = match &self.range {
            Range::Numbers([low, high]) => !(low < high && low.is_finite() && high.is_finite()),
            Range::Words(words) => words.is_empty(),
            Range::Open => false,
        };
        if empty {
            wrong(
                "has an empty range",
                "write the lowest and the highest number, or a list of words",
            );
        } else if self
            .default
            .as_ref()
            .is_some_and(|value| !self.allows(value))
        {
            wrong(
                "has a default outside its own range",
                "take a default that is allowed",
            );
        }
        errors
    }
}
