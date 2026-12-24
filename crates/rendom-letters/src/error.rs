//! Error constructors for `rendom-letters` (`letters.*`).

use rendom_core::{Error, Failure};

pub(crate) fn not_found(code: &str, message: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::NotFound, code, message, next)
}

pub(crate) fn refused(code: &str, message: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

pub(crate) fn engine(code: &str, message: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::Engine, code, message, next)
}
