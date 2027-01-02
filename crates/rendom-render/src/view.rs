use rendom_core::{Error, Failure};
use std::fmt;
use std::str::FromStr;

/// What to show at the current time, independent of render quality.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    /// The finished film picture.
    #[default]
    Film = 0,
    /// Neutral material with soft directional shading.
    Clay = 1,
    /// Real triangle edges over clay.
    Wire = 2,
    /// Camera-space depth, near bright and far dark.
    Depth = 3,
    /// Shaded world-space normals mapped from [-1, 1] to [0, 1].
    Normals = 4,
    /// Neutral grey surfaces under the film lighting.
    Light = 5,
    /// Fast visibility stage diagnostic.
    Hidden = 7,
    /// Fast reflection stage diagnostic.
    Mirrors = 8,
}

impl View {
    pub const ALL: [Self; 8] = [
        Self::Film,
        Self::Clay,
        Self::Wire,
        Self::Depth,
        Self::Normals,
        Self::Light,
        Self::Hidden,
        Self::Mirrors,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Film => "film",
            Self::Clay => "clay",
            Self::Wire => "wire",
            Self::Depth => "depth",
            Self::Normals => "normals",
            Self::Light => "light",
            Self::Hidden => "hidden",
            Self::Mirrors => "mirrors",
        }
    }

    pub(crate) fn unavailable(self) -> Error {
        let next = match self {
            Self::Hidden | Self::Mirrors => "use --quality fast, or select --view film to keep this quality",
            _ => "use --quality draft, or select --view film to keep this quality",
        };
        Error::new(
            Failure::Refused,
            "render.view_unavailable",
            format!("The {self} view is unavailable for this rendering path"),
            next,
        )
    }
}

impl fmt::Display for View {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for View {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|view| view.name() == name)
            .ok_or_else(|| {
                Error::new(
                    Failure::Usage,
                    "render.view_unknown",
                    format!(r#"unknown view "{name}""#),
                    "use --view film, clay, wire, depth, normals, light, hidden or mirrors",
                )
            })
    }
}
