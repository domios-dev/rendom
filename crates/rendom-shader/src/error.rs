use serde::{Deserialize, Serialize};
use std::fmt;

/// A line somebody wrote: in a shader, or in the Rust code that declared a pass.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Place {
    pub file: String,
    /// Counted from 1.
    pub line: u32,
    /// Counted from 1; 0 when unknown.
    pub column: u32,
}

/// One remark of the shader compiler.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    /// The compiler's own number, such as `E30015`.
    pub code: String,
    /// `error`, `warning` or `note`.
    pub severity: String,
    pub message: String,
    pub place: Option<Place>,
}

/// The one error type of the GPU crates. `serde_json::to_string(&error)` gives what the command line prints.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Error {
    /// Stable, for programs: `SHADER_COMPILE`, `GPU_DEVICE_LOST` and so on.
    pub code: &'static str,
    pub message: String,
    /// What to do now.
    pub next_step: String,
    /// The author's own line, where there is one.
    pub place: Option<Place>,
    /// Everything the shader compiler said, the first error included.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<Diagnostic>,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(
        code: &'static str,
        message: impl Into<String>,
        next_step: impl Into<String>,
    ) -> Self {
        Error {
            code,
            message: message.into(),
            next_step: next_step.into(),
            place: None,
            diagnostics: vec![],
        }
    }

    /// The same error, pointing at a line of Rust code.
    pub fn at(mut self, l: &std::panic::Location<'_>) -> Self {
        self.place.get_or_insert(Place {
            file: l.file().replace('\\', "/"),
            line: l.line(),
            column: l.column(),
        });
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(p) = &self.place {
            write!(f, "{}:{}:{}: ", p.file, p.line, p.column)?;
        }
        write!(
            f,
            "{} [{}]\n  next step: {}",
            self.message, self.code, self.next_step
        )
    }
}

impl std::error::Error for Error {}
