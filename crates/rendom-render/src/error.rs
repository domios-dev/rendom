//! Errors of the crates without `rendom-core`, in the words of the envelope. The only place.

use rendom_core::{Error, Failure};
use rendom_image::ImageError;

/// An error of the shader compiler, the card or the pass list. All remarks of the compiler
/// come along, each with its own line.
pub fn of_card(error: rendom_shader::Error) -> Error {
    let first = Error::new(Failure::Engine, error.code, error.message, error.next_step);
    let mut first = match &error.place {
        Some(place) => first.at(&place.file, place.line),
        None => first,
    };
    let others = error.diagnostics.iter().filter(|remark| {
        remark.severity == "error" && remark.place.is_some() && remark.place != error.place
    });
    first.more = others
        .map(|remark| {
            let place = remark.place.as_ref().expect("only those with a place");
            let next = format!("Correct line {} of {}.", place.line, place.file);
            let message = format!("{} ({})", remark.message, remark.code);
            Error::new(Failure::Engine, error.code, message, next).at(&place.file, place.line)
        })
        .collect();
    first
}

/// An error of the picture types. It means that this crate has put a frame together wrongly.
pub fn of_image(error: ImageError) -> Error {
    Error::new(
        Failure::Engine,
        error.code(),
        error.to_string(),
        error.next_step(),
    )
}

/// The content asks for something that the passes cannot do.
pub(crate) fn refused(code: &str, message: impl Into<String>, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}
