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
}

impl View {
    pub const ALL: [Self; 6] = [
        Self::Film,
        Self::Clay,
        Self::Wire,
        Self::Depth,
        Self::Normals,
        Self::Light,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Film => "film",
            Self::Clay => "clay",
            Self::Wire => "wire",
            Self::Depth => "depth",
            Self::Normals => "normals",
            Self::Light => "light",
        }
    }

    pub(crate) fn unavailable(self) -> Error {
        Error::new(
            Failure::Refused,
            "render.view_unavailable",
            format!("The {self} view is unavailable for this rendering path"),
            "use --view film, or use --quality fast on a scene with baked distance forms",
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
                    "use --view film, clay, wire, depth, normals or light",
                )
            })
    }
}
