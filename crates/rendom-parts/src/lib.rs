//! Use a thing more than once: parts with knobs, and repeats in a row or a ring.
//!
//! Both are **unfolded** into ordinary objects and groups before `rendom_layout::solve` runs, so
//! solver, check, probe and renderer know nothing of them. The text in `scene.json`:
//!
//! ```json
//! "parts": {"tower": {
//!   "with": {"roof": {"unit": "m", "range": [3, 12], "default": 7, "see": "how tall the roof is"}},
//!   "objects": [
//!     {"name": "wall", "class": "tower", "size": ["self", "self", "self-$roof"], "look": "slate"},
//!     {"name": "roof", "class": "tower", "size": ["self", "self", "$roof"], "on": "wall", "look": "slate"}]}},
//! "objects": [
//!   {"name": "west_tower", "class": "tower", "size": [10, 10, 41], "on": "rock", "part": "tower", "with": {"roof": 5}},
//!   {"name": "tower", "class": "tower", "size": [6, 6, 30], "on": "rock", "part": "tower",
//!    "repeat": {"count": 6, "around": "rock", "radius": 20}}]
//! ```
//!
//! - **`self`** is the box that `size` gives at the object. Sizes in a part are written with it. A
//!   member that does not say what it stands on stands on the floor of `self`, in its middle;
//!   `inside`, `align` and `on` may name `self`; `at` counts from its middle. Members together
//!   fill the box, else the size at the object would not be true (`part.box`).
//! - **`$roof`** is the value of the knob `roof`, anywhere in a member.
//! - **Repeats** are `{"count", "along": "x" | "y" | "z", "gap"}` or `{"count", "around", "radius"}`. The
//!   relations of the object place the whole row; along z each copy stands on the one before. The first of a ring stands to the right (+X) of
//!   the middle, the others follow counterclockwise seen from above.
//! - **Names:** `west_tower/wall`; `tower/3`, and with a part `tower/3_wall`. The name without a
//!   stroke is the group of all.
//! - The knob **`seed`** is special: left out, every copy gets its own from its name; given, all
//!   copies of a repeat share it.
//! - Keys of the object that are not used up here (`seen`, `look`, `into`, ...) go on to every
//!   member and win over what the part says.
//!
//! # Tables of stones
//!
//! ```json
//! "build": {"kind": "pieces", "table": {"made_by": {"script": "stones.py", "with": {"seed": "$seed"}}}}
//! ```
//!
//! The script lies in the folder of the film and holds a function `table(size, **with)`, which
//! gives the columns: `{"id": ("u32", [...]), "rest_place": ("vec3", [...]), ...}`. The size comes
//! from the object and nowhere else. The scene lists each table that was made under `tables`, on
//! one line, by the digest of script, parameters and size. An object whose digest is not in the
//! list is refused as `table.stale`: nobody draws old stones. [`plan`] makes what is missing, and
//! [`clean`] removes files that nothing speaks of any more. A copy in a repeat without a part gets
//! a `seed` of its own, if none is given.
//!
//! Walls and falling snow need no script: `{"made_by": {"builtin": "wall", "with": {"course": 0.4}}}`, see
//! [`BUILTINS`]. One of them, `window_frame`, brings the shapes of its stones along. Single stones have names too, for
//! the list `shapes` of an object: [`STONES`].
//!
//! [`unfold`] does this, [`split`] writes the result into the scene for good, [`changes`] tells
//! which uses a change has reached, and [`guard`] refuses to change one member alone.

mod builtin;
mod changes;
mod measure;
mod part;
mod place;
mod puffs;
mod split;
mod stones;
mod tables;
mod unfold;

pub use builtin::{BUILTINS, Builtin, pointed_frame};
pub use changes::{Changes, OwnChange, PartChange, changes, guard};
pub use part::{Part, read_parts};
pub use puffs::{Hits, ON_HITS, begins, look_at_hits, simulations};
pub use stones::{EDGES, Mason, STONES, unfold_stones};
pub use split::{Split, repeats_a_part, split, split_copies, split_in};
pub use tables::{Cleaned, Job, Made, OldTable, Plan, clean, plan};
pub use unfold::{Counts, Origin, Unfolded, is_written, unfold, unfold_value};

use rendom_core::{Error, Failure};
use serde_json::{Map, Value};

/// A JSON object, such as one entry of `objects`.
pub(crate) type Entry = Map<String, Value>;

pub(crate) fn refused(code: &str, message: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

pub(crate) fn unknown<'a>(
    what: &str,
    name: &str,
    known: impl IntoIterator<Item = &'a str>,
    next: impl Into<String>,
) -> Error {
    let near = rendom_layout::nearest_names(name, known, 5);
    let message = format!("no {what} \"{name}\"; nearest: {}", near.join(", "));
    Error::new(Failure::NotFound, "scene.unknown_name", message, next)
}

/// The entries of a list of the scene, `objects` or `groups`.
pub(crate) fn entries<'a>(scene: &'a Value, list: &str) -> impl Iterator<Item = &'a Entry> {
    let list = scene.get(list).and_then(Value::as_array);
    list.into_iter().flatten().filter_map(Value::as_object)
}

pub(crate) fn name_of(entry: &Entry) -> &str {
    entry.get("name").and_then(Value::as_str).unwrap_or("")
}
