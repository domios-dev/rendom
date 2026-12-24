//! Bundled free-licence fonts and external font loading.
//!
//! Two fonts with SIL Open Font License 1.1 live beside their licences in `assets/fonts/`:
//! - Written (handwritten brush script): Caveat (`Caveat-Variable.ttf`, `LICENSE_CAVEAT_OFL.txt`)
//! - Plain (clean humanist sans): Fira Sans Regular (`FiraSans-Regular.ttf`, `LICENSE_FIRA_SANS_OFL.txt`)
//!
//! External fonts may be loaded by path, and are never copied into any film folder.

use crate::error::{not_found, refused};
use rendom_core::{Digest, Error};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The bundled written font bytes (Caveat, SIL OFL 1.1).
const WRITTEN_FONT_BYTES: &[u8] = include_bytes!("../assets/fonts/Caveat-Variable.ttf");
/// The bundled written font licence text.
pub const WRITTEN_LICENCE_TEXT: &str = include_str!("../assets/fonts/LICENSE_CAVEAT_OFL.txt");
/// Repository path to the written font licence file.
pub const WRITTEN_LICENCE_PATH: &str = "crates/rendom-letters/assets/fonts/LICENSE_CAVEAT_OFL.txt";
/// Repository path to the written font file.
pub const WRITTEN_FONT_PATH: &str = "crates/rendom-letters/assets/fonts/Caveat-Variable.ttf";

/// The bundled plain font bytes (Fira Sans Regular, SIL OFL 1.1).
const PLAIN_FONT_BYTES: &[u8] = include_bytes!("../assets/fonts/FiraSans-Regular.ttf");
/// The bundled plain font licence text.
pub const PLAIN_LICENCE_TEXT: &str = include_str!("../assets/fonts/LICENSE_FIRA_SANS_OFL.txt");
/// Repository path to the plain font licence file.
pub const PLAIN_LICENCE_PATH: &str = "crates/rendom-letters/assets/fonts/LICENSE_FIRA_SANS_OFL.txt";
/// Repository path to the plain font file.
pub const PLAIN_FONT_PATH: &str = "crates/rendom-letters/assets/fonts/FiraSans-Regular.ttf";

/// Default variable weight for the bundled written font (`Caveat` SemiBold = 600).
const WRITTEN_DEFAULT_WEIGHT: f32 = 600.0;

/// One of the two free-licence fonts bundled in the repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinFont {
    /// Handwritten brush script with Latin and Cyrillic, kerning, and contextual alternates (Caveat).
    Written,
    /// Clean sans-serif with sharp corners, Latin and Cyrillic, kerning, and ligatures (Fira Sans Regular).
    Plain,
}

impl BuiltinFont {
    /// Both bundled fonts.
    pub const ALL: [Self; 2] = [Self::Written, Self::Plain];

    /// Human-readable font name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Written => "Caveat",
            Self::Plain => "Fira Sans Regular",
        }
    }

    /// Short style label.
    pub const fn style(self) -> &'static str {
        match self {
            Self::Written => "written",
            Self::Plain => "plain",
        }
    }

    /// Short licence identifier.
    pub const fn licence(self) -> &'static str {
        "SIL Open Font License 1.1"
    }

    /// Repository-relative path to the font file.
    pub const fn repo_path(self) -> &'static str {
        match self {
            Self::Written => WRITTEN_FONT_PATH,
            Self::Plain => PLAIN_FONT_PATH,
        }
    }

    /// Repository-relative path to the licence file standing beside the font.
    pub const fn licence_path(self) -> &'static str {
        match self {
            Self::Written => WRITTEN_LICENCE_PATH,
            Self::Plain => PLAIN_LICENCE_PATH,
        }
    }

    /// Full text of the licence file standing beside the font.
    pub const fn licence_text(self) -> &'static str {
        match self {
            Self::Written => WRITTEN_LICENCE_TEXT,
            Self::Plain => PLAIN_LICENCE_TEXT,
        }
    }

    /// Raw TrueType font bytes.
    pub const fn bytes(self) -> &'static [u8] {
        match self {
            Self::Written => WRITTEN_FONT_BYTES,
            Self::Plain => PLAIN_FONT_BYTES,
        }
    }

    /// SHA-256 digest of the font bytes.
    pub fn digest(self) -> Digest {
        Digest::of(self.bytes())
    }

    /// Provenance record naming font, licence, and digest.
    pub fn info(self) -> FontInfo {
        FontInfo {
            name: self.name().to_owned(),
            style: self.style().to_owned(),
            licence: self.licence().to_owned(),
            licence_file: Some(self.licence_path().to_owned()),
            digest: self.digest(),
            variation_weight: match self {
                Self::Written => Some(WRITTEN_DEFAULT_WEIGHT),
                Self::Plain => None,
            },
        }
    }
}

/// Where a font comes from. External paths are read in place and never copied into a film folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FontSource {
    /// One of the two bundled free-licence fonts.
    Builtin(BuiltinFont),
    /// Any TrueType/OpenType font file on disk, read by path and never copied.
    Path(PathBuf),
    /// In-memory font bytes with declared name and licence.
    Bytes {
        name: String,
        licence: String,
        bytes: Vec<u8>,
    },
}

impl From<BuiltinFont> for FontSource {
    fn from(font: BuiltinFont) -> Self {
        Self::Builtin(font)
    }
}

/// Provenance of the font that produced a baked lettering artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FontInfo {
    /// Font family / display name.
    pub name: String,
    /// `"written"`, `"plain"`, or `"external"`.
    pub style: String,
    /// Licence name or note.
    pub licence: String,
    /// Repository-relative path to the licence file when bundled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub licence_file: Option<String>,
    /// SHA-256 digest of the exact font bytes.
    pub digest: Digest,
    /// Applied variable `wght` axis value, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation_weight: Option<f32>,
}

/// A validated font loaded into memory, ready for shaping and outline extraction.
#[derive(Debug, Clone)]
pub struct LoadedFont {
    bytes: Vec<u8>,
    info: FontInfo,
}

impl LoadedFont {
    /// Loads a bundled or external font and validates that it parses cleanly.
    pub fn load(source: &FontSource) -> Result<Self, Error> {
        let (bytes, info) = match source {
            FontSource::Builtin(b) => (b.bytes().to_vec(), b.info()),
            FontSource::Path(path) => load_external_path(path)?,
            FontSource::Bytes {
                name,
                licence,
                bytes,
            } => {
                let digest = Digest::of(bytes);
                (
                    bytes.clone(),
                    FontInfo {
                        name: name.clone(),
                        style: "external".to_owned(),
                        licence: licence.clone(),
                        licence_file: None,
                        digest,
                        variation_weight: None,
                    },
                )
            }
        };

        // Validate that the font parses with both ttf-parser and rustybuzz.
        ttf_parser::Face::parse(&bytes, 0).map_err(|err| {
            refused(
                "letters.font_invalid",
                format!("font \"{}\" cannot be parsed: {err}", info.name),
                "supply a valid TrueType (.ttf) or OpenType (.otf) font file",
            )
        })?;
        rustybuzz::Face::from_slice(&bytes, 0).ok_or_else(|| {
            refused(
                "letters.font_invalid",
                format!("font \"{}\" cannot be shaped by rustybuzz", info.name),
                "supply a valid TrueType (.ttf) or OpenType (.otf) font file",
            )
        })?;

        Ok(Self { bytes, info })
    }

    /// Loads one of the two bundled fonts.
    pub fn builtin(font: BuiltinFont) -> Self {
        Self::load(&FontSource::Builtin(font)).expect("bundled font must parse")
    }

    /// Returns a copy with an explicit variable weight (`wght`) override when supported.
    pub fn with_weight(mut self, weight: Option<f32>) -> Self {
        self.info.variation_weight = weight;
        self
    }

    /// Provenance record (name, licence, digest).
    pub fn info(&self) -> &FontInfo {
        &self.info
    }

    /// Raw bytes of the loaded font.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Parses a `ttf_parser::Face` with the configured variation weight applied.
    pub(crate) fn ttf_face(&self) -> Result<ttf_parser::Face<'_>, Error> {
        let mut face = ttf_parser::Face::parse(&self.bytes, 0).map_err(|err| {
            refused(
                "letters.font_invalid",
                format!("font \"{}\" cannot be parsed: {err}", self.info.name),
                "supply a valid TrueType or OpenType font file",
            )
        })?;
        if let Some(wght) = self.info.variation_weight
            && face.is_variable()
        {
            let _ = face.set_variation(ttf_parser::Tag::from_bytes(b"wght"), wght);
        }
        Ok(face)
    }

    /// Parses a `rustybuzz::Face` with the configured variation weight applied.
    pub(crate) fn buzz_face(&self) -> Result<rustybuzz::Face<'_>, Error> {
        let mut face = rustybuzz::Face::from_slice(&self.bytes, 0).ok_or_else(|| {
            refused(
                "letters.font_invalid",
                format!("font \"{}\" cannot be shaped", self.info.name),
                "supply a valid TrueType or OpenType font file",
            )
        })?;
        if let Some(wght) = self.info.variation_weight
            && face.is_variable()
        {
            face.set_variations(&[rustybuzz::Variation {
                tag: rustybuzz::ttf_parser::Tag::from_bytes(b"wght"),
                value: wght,
            }]);
        }
        Ok(face)
    }
}

fn load_external_path(path: &Path) -> Result<(Vec<u8>, FontInfo), Error> {
    let shown = path.to_string_lossy().replace('\\', "/");
    let bytes = std::fs::read(path).map_err(|err| {
        not_found(
            "letters.font_not_found",
            format!("cannot read font \"{shown}\": {err}"),
            "check the path to the font file or use BuiltinFont::Written / BuiltinFont::Plain",
        )
    })?;
    let digest = Digest::of(&bytes);
    let fallback_name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "external".to_owned());
    let name = ttf_parser::Face::parse(&bytes, 0)
        .ok()
        .and_then(|face| {
            face.names()
                .into_iter()
                .find(|n| n.name_id == ttf_parser::name_id::FULL_NAME && n.is_unicode())
                .and_then(|n| n.to_string())
        })
        .unwrap_or(fallback_name);

    Ok((
        bytes,
        FontInfo {
            name,
            style: "external".to_owned(),
            licence: "external (user-supplied path; verify licence before distribution)".to_owned(),
            licence_file: None,
            digest,
            variation_weight: None,
        },
    ))
}
