//! Atomic PNG and JSON output delegated to `rendom-output`.

use rendom_core::{Error, Failure};
use rendom_image::Image;
use rendom_output::{OutputError, PngCompression, PngWriteOptions, write_atomically, write_png};
use serde::Serialize;
use std::io::Write;
use std::path::Path;

/// Maps a [`rendom_output::OutputError`] into the shared [`rendom_core::Error`].
pub(crate) fn map_output_error(err: OutputError) -> Error {
    Error::new(Failure::Engine, err.code.as_str(), err.message, err.next_step)
}

/// Atomically writes a sheet `Image` to a PNG file via `rendom-output`.
pub fn write_sheet_png(image: &Image, path: &Path) -> Result<(), Error> {
    write_png(path, image, PngWriteOptions::default()).map_err(map_output_error)
}

/// Atomically writes a sheet `Image` to a PNG file using fast lossless compression.
pub fn write_sheet_png_fast(image: &Image, path: &Path) -> Result<(), Error> {
    write_png(
        path,
        image,
        PngWriteOptions {
            compression: PngCompression::Fast,
            ..Default::default()
        },
    )
    .map_err(map_output_error)
}

/// Atomically writes pretty-printed JSON to `path` via `rendom-output`.
pub fn write_json_atomic<T: Serialize>(value: &T, path: &Path) -> Result<(), Error> {
    let json = serde_json::to_string_pretty(value).map_err(|e| {
        Error::new(
            Failure::Engine,
            "sheet.io",
            format!("cannot serialize JSON: {e}"),
            "check that numeric values are finite",
        )
    })?;
    write_atomically(path, true, |file| {
        file.write_all(json.as_bytes())
            .and_then(|()| file.write_all(b"\n"))
            .map_err(|e| OutputError::from_io(e, path, "write JSON"))
    })
    .map_err(map_output_error)
}
