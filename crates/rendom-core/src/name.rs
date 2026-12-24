//! Stable names, and the number the card sees instead of a name.

use crate::error::{Error, Failure};
use serde::{Deserialize, Serialize};

/// A name of an object, group, shot, strike or attribute: words of `a-z`, `0-9` and `_`,
/// each starting with a letter, joined by dots (`tower.hit`).
///
/// A member of a part or of a repeat has one stroke after the name of the whole, and the word
/// after it may start with a digit: `west_tower/roof`, `tower/3`, and for its values
/// `tower/3.glow`. The engine makes these names; nobody writes them for a new thing.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Name(String);

impl Name {
    /// Checks and takes over a name.
    pub fn new(text: &str) -> Result<Self, Error> {
        let letters = |word: &str| {
            word.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        };
        let word = |word: &str| word.starts_with(|c: char| c.is_ascii_lowercase()) && letters(word);
        let good = match text.split_once('/') {
            None => text.split('.').all(word),
            Some((whole, member)) => {
                let mut words = member.split('.');
                let first = words.next().unwrap_or_default();
                word(whole)
                    && first.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
                    && letters(first)
                    && words.all(word)
            }
        };
        if good {
            Ok(Self(text.to_owned()))
        } else {
            Err(Error::new(
                Failure::Refused,
                "name.invalid",
                format!("\"{text}\" is not a name"),
                "use a-z, 0-9 and _, start with a letter, join words with a dot: tower.hit; \
                 a member of a part or repeat has one stroke: tower/3",
            ))
        }
    }

    /// The name as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Is this the name of a member of a part or a repeat: `tower/3`?
    pub fn is_member(&self) -> bool {
        self.0.contains('/')
    }

    /// The name inside a constant of a shader: capitals, `_` for a dot, and `_part_` for
    /// the stroke: `west_tower/roof` is `WEST_TOWER_part_ROOF`. No other name has small
    /// letters there, so `tower/3` and `tower_3` stay two names.
    pub fn in_shader(&self) -> String {
        let word = |text: &str| text.replace('.', "_").to_uppercase();
        let words: Vec<String> = self.0.split('/').map(word).collect();
        words.join("_part_")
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
