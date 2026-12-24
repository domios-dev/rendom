//! Stable names, and the number the card sees instead of a name.

use crate::error::{Error, Failure};
use serde::{Deserialize, Serialize};

/// A name of an object, group, shot, strike or attribute: words of `a-z`, `0-9` and `_`,
/// each starting with a letter, joined by dots (`tower.hit`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Name(String);

impl Name {
    /// Checks and takes over a name.
    pub fn new(text: &str) -> Result<Self, Error> {
        let good = text.split('.').all(|word| {
            word.starts_with(|c: char| c.is_ascii_lowercase())
                && word
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        });
        if good {
            Ok(Self(text.to_owned()))
        } else {
            Err(Error::new(
                Failure::Refused,
                "name.invalid",
                format!("\"{text}\" is not a name"),
                "use a-z, 0-9 and _, start with a letter, join words with a dot: tower.hit",
            ))
        }
    }

    /// The name as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The id of the object with this name. It depends on the name alone, so adding,
    /// removing or moving other objects never changes it. Two names with the same id are
    /// refused by the scene.
    pub fn object_id(&self) -> ObjectId {
        // FNV-1a, 32 bit.
        let hash = self.0.bytes().fold(0x811c_9dc5_u32, |hash, byte| {
            (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
        });
        ObjectId(hash.max(1))
    }
}

impl std::fmt::Display for Name {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for Name {
    type Error = Error;
    fn try_from(text: String) -> Result<Self, Error> {
        Self::new(&text)
    }
}

impl From<Name> for String {
    fn from(name: Name) -> String {
        name.0
    }
}

/// The number of an object in buffers and in the id layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ObjectId(pub u32);

impl ObjectId {
    /// No object: the background.
    pub const NONE: Self = Self(0);
}
