//! Materials, noise, relief, water and post as Slang functions.
//!
//! A material is a function of a point, a seed and parameters. It knows no scene, no hit and no light.
//!
//! ```slang
//! #include "rendom/shading/stone.slang"
//! StructuredBuffer<Look> look;
//! Skin s = stone(hit.pattern_point + hit.pattern_offset, normal, up, edge, pixel, seed, look[0].slate);
//! float3 out = surface_light(s, to_light, to_eye) * light;       // light 1 on a white matte face shows 1
//! ```
//!
//! - **Files.** [`slang_files`] gives every Slang file with the name to include it by. Hand them to the compiler as
//!   library files; `params.slang` is written from the table in [`params`].
//! - **Values.** [`Look`] is the buffer `look`. [`Look::read_json`] changes values by name; nothing is compiled.
//! - **Own materials.** A film declares its own parameters with [`param_block!`] and [`param_set!`] and gets the same
//!   file format, checks and Slang text.
extern crate self as rendom_shading;

pub mod params;
pub mod presets;

pub use params::{Group, Kind, Look, Metal, Pane, ParamBlock, ParamSet, Post, Stone, Value, Water};
pub use presets::{PRESETS, Preset, PresetValue};

/// Every Slang file of this crate: the name for `#include`, and the text.
pub fn slang_files() -> Vec<(&'static str, String)> {
    let mut files = vec![(
        "rendom/shading/params.slang",
        params::slang_file::<Look>("LOOK"),
    )];
    macro_rules! add {
        ($($name:literal),*) => {$(
            files.push((concat!("rendom/shading/", $name), include_str!(concat!("../slang/rendom/shading/", $name)).into()));
        )*};
    }
    add!(
        "noise.slang",
        "surface.slang",
        "stone.slang",
        "block.slang",
        "water.slang",
        "glow.slang",
        "metal.slang",
        "post.slang"
    );
    files
}
