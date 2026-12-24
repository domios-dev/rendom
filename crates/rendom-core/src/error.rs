//! One error and one envelope for every command (`docs/AGENT_WORKFLOW.md`, section 7).

use serde::{Deserialize, Serialize};

/// The kind of a failure. It decides the exit code of the process and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Failure {
    /// The command was written wrongly.
    Usage,
    /// A name, file, strike or revision does not exist.
    NotFound,
    /// Somebody else changed the thing first.
    Conflict,
    /// The engine, the card, the disk or a shader failed.
    Engine,
    /// A check refused the content.
    Refused,
}

impl Failure {
    /// The exit code of the process. Success is 0.
    pub const fn exit_code(self) -> i32 {
        match self {
            Self::Usage => 2,
            Self::NotFound => 3,
            Self::Conflict => 4,
            Self::Engine => 5,
            Self::Refused => 6,
        }
    }
}

/// The line somebody has to open to repair an error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Place {
    /// Path as the author wrote it.
    pub file: String,
    /// Line, counted from 1.
    pub line: u32,
}

/// What went wrong and what to do next.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Error {
    /// Lower case with a dot: `scene.unknown_name`. Never changes once it is in use.
    pub code: String,
    /// What is wrong, in one sentence, with the names and values involved.
    pub message: String,
    /// The next step: best a command that can be run as it stands.
    pub next: String,
    /// File and line, where there is one.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub place: Option<Box<Place>>,
    /// Further failures found in the same run, each with its own next step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub more: Vec<Error>,
    /// Decides the exit code; not written into the envelope.
    #[serde(skip, default = "engine")]
    pub failure: Failure,
}

fn engine() -> Failure {
    Failure::Engine
}

impl Error {
    /// An error without a place in a file.
    pub fn new(
        failure: Failure,
        code: &str,
        message: impl Into<String>,
        next: impl Into<String>,
    ) -> Self {
        Self {
            code: code.to_owned(),
            message: message.into(),
            next: next.into(),
            place: None,
            more: Vec::new(),
            failure,
        }
    }

    /// Adds the file and the line, counted from 1.
    pub fn at(mut self, file: impl Into<String>, line: u32) -> Self {
        self.place = Some(Box::new(Place {
            file: file.into(),
            line,
        }));
        self
    }

    /// One error out of all that were found: the first carries the others. `None` for an empty list.
    pub fn all(errors: Vec<Error>) -> Option<Self> {
        let mut errors = errors.into_iter();
        let mut first = errors.next()?;
        first.more.extend(errors);
        Some(first)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {} (next: {})", self.code, self.message, self.next)
    }
}

impl std::error::Error for Error {}

/// The one answer of every command on standard output.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    /// The command as `noun verb`.
    pub command: String,
    /// The data and the possible next commands, or the error.
    pub result: Result<(serde_json::Value, Vec<String>), Error>,
}

impl Envelope {
    /// `{ok, command, data, next}` or `{ok: false, command, error}`.
    pub fn to_json(&self) -> serde_json::Value {
        match &self.result {
            Ok((data, next)) => serde_json::json!({
                "ok": true, "command": self.command, "data": data, "next": next
            }),
            Err(error) => serde_json::json!({
                "ok": false, "command": self.command, "error": error
            }),
        }
    }

    /// The exit code that belongs to this answer.
    pub fn exit_code(&self) -> i32 {
        match &self.result {
            Ok(_) => 0,
            Err(error) => error.failure.exit_code(),
        }
    }
}
