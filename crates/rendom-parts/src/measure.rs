//! One number of a `size`: metres, or another thing's measure plus or minus metres.

use crate::refused;
use rendom_core::Error;
use serde_json::Value;

/// `41`, `lawn+0.3`, `self-7`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Measure {
    /// The thing whose measure on the same axis is taken.
    pub of: Option<String>,
    /// Metres added to it, or the measure itself.
    pub add: f64,
}

/// A number as one writes it: `34`, not `34.0`.
pub(crate) fn number(value: f64) -> Value {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        Value::from(value as i64)
    } else {
        Value::from(value)
    }
}

impl Measure {
    /// Reads one value. Any number of terms may be added, but only one of them may be a name;
    /// `knob` gives the value of `$name`.
    pub fn read(
        value: &Value,
        mut knob: impl FnMut(&str) -> Result<f64, Error>,
    ) -> Result<Self, Error> {
        let wrong = || {
            refused(
                "size.invalid_ref",
                format!("{value} is not a measure"),
                "write metres, or one name with metres: \"self-7\", \"lawn+0.3\"; in a part also \
                 a knob: \"self-$roof\"",
            )
        };
        if let Some(add) = value.as_f64() {
            return Ok(Self { of: None, add });
        }
        let mut rest = value.as_str().ok_or_else(wrong)?.trim();
        let mut found = Self { of: None, add: 0.0 };
        let mut sign = 1.0;
        if let Some(positive) = rest.strip_prefix('-') {
            (sign, rest) = (-1.0, positive);
        }
        loop {
            let end = rest.find(['+', '-']).unwrap_or(rest.len());
            let term = rest[..end].trim();
            if let Some(name) = term.strip_prefix('$') {
                found.add += sign * knob(name)?;
            } else if let Ok(metres) = term.parse::<f64>() {
                found.add += sign * metres;
            } else if term.is_empty() || found.of.is_some() || sign < 0.0 {
                return Err(wrong());
            } else {
                found.of = Some(term.to_owned());
            }
            if end == rest.len() {
                return Ok(found);
            }
            sign = if rest[end..].starts_with('-') {
                -1.0
            } else {
                1.0
            };
            rest = &rest[end + 1..];
        }
    }

    /// The same measure, with `base` in the place of the name.
    pub fn on(&self, base: &Measure) -> Self {
        Self {
            of: base.of.clone(),
            add: base.add + self.add,
        }
    }

    /// As it stands in a scene text.
    pub fn write(&self) -> Value {
        match &self.of {
            None => number(self.add),
            Some(name) if self.add == 0.0 => Value::from(name.as_str()),
            Some(name) => Value::from(format!("{name}{:+}", self.add)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn read(value: Value) -> Result<Measure, Error> {
        Measure::read(&value, |name| {
            assert_eq!(name, "roof");
            Ok(7.0)
        })
    }

    #[test]
    fn terms_are_added_and_written_back() {
        for (text, back) in [
            (json!(41), json!(41)),
            (json!("lawn+0.3"), json!("lawn+0.3")),
            (json!("self-$roof - 1"), json!("self-8")),
            (json!("$roof"), json!(7)),
            (json!("10-$roof"), json!(3)),
        ] {
            assert_eq!(read(text).unwrap().write(), back);
        }
        let member = read(json!("self-$roof")).unwrap();
        let own = read(json!("lawn+0.5")).unwrap();
        assert_eq!(member.on(&own).write(), json!("lawn-6.5"));
        for wrong in [
            json!("self+lawn"),
            json!("7-self"),
            json!(""),
            json!("self+"),
            json!(null),
        ] {
            assert_eq!(read(wrong).unwrap_err().code, "size.invalid_ref");
        }
    }
}
