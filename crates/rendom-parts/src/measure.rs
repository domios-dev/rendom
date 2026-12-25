//! One number of a `size`: metres, or another thing's measure, or a share of it, plus or minus metres.

use crate::refused;
use rendom_core::Error;
use serde_json::Value;

/// `41`, `lawn+0.3`, `self-7`, `self/2-1`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Measure {
    /// The thing whose measure on the same axis is taken.
    pub of: Option<String>,
    /// How much of it: 0.5 is half.
    pub by: f64,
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
    /// Metres and nothing else.
    pub fn plain(metres: f64) -> Self {
        Self {
            of: None,
            by: 1.0,
            add: metres,
        }
    }

    /// Reads one value. Any number of terms may be added, each with `/2` or `*0.5` behind it, but only one of them may be a name;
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
                 a knob, \"self-$roof\", or a share, \"self/2\"",
            )
        };
        if let Some(add) = value.as_f64() {
            return Ok(Self::plain(add));
        }
        let mut rest = value.as_str().ok_or_else(wrong)?.trim();
        let mut found = Self::plain(0.0);
        let mut sign = 1.0;
        if let Some(positive) = rest.strip_prefix('-') {
            (sign, rest) = (-1.0, positive);
        }
        loop {
            let end = rest.find(['+', '-']).unwrap_or(rest.len());
            let (term, share) = share(rest[..end].trim()).ok_or_else(wrong)?;
            if let Some(name) = term.strip_prefix('$') {
                found.add += sign * share * knob(name)?;
            } else if let Ok(metres) = term.parse::<f64>() {
                found.add += sign * share * metres;
            } else if term.is_empty() || found.of.is_some() || sign < 0.0 {
                return Err(wrong());
            } else {
                found.of = Some(term.to_owned());
                found.by = share;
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
            by: self.by * base.by,
            add: self.by * base.add + self.add,
        }
    }

    /// As it stands in a scene text. A share of a thing has no form there; it is written in metres.
    pub fn write(&self) -> Value {
        match &self.of {
            None => number(self.add),
            Some(name) if self.add == 0.0 => Value::from(name.as_str()),
            Some(name) => Value::from(format!("{name}{:+}", self.add)),
        }
    }
}

/// `self/2` is `self` and 0.5.
fn share(term: &str) -> Option<(&str, f64)> {
    let Some(at) = term.find(['/', '*']) else {
        return Some((term, 1.0));
    };
    let (name, number) = (term[..at].trim(), term[at + 1..].trim());
    // `west/wall` is a member of west, `tower/2` its second copy: neither is a share.
    if term.as_bytes()[at] == b'/'
        && name != "self"
        && !name.starts_with('$')
        && name.parse::<f64>().is_err()
    {
        return Some((term, 1.0));
    }
    let number = number
        .parse::<f64>()
        .ok()
        .filter(|number| *number > 0.0 && number.is_finite())?;
    Some((
        name,
        if term.as_bytes()[at] == b'/' {
            1.0 / number
        } else {
            number
        },
    ))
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
            (json!("$roof/2+1"), json!(4.5)),
        ] {
            assert_eq!(read(text).unwrap().write(), back);
        }
        let member = read(json!("self-$roof")).unwrap();
        let own = read(json!("lawn+0.5")).unwrap();
        assert_eq!(member.on(&own).write(), json!("lawn-6.5"));
        let half = read(json!("self/2-1")).unwrap();
        assert_eq!(half.on(&Measure::plain(12.0)).write(), json!(5));
        assert_eq!(read(json!("self*0.25")).unwrap().by, 0.25);
        let copy = read(json!("tower/2-18")).unwrap();
        assert_eq!((copy.of.as_deref(), copy.by), (Some("tower/2"), 1.0));
        for wrong in [
            json!("self/0"),
            json!("self/x"),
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
