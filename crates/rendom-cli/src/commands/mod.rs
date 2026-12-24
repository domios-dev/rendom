//! All other commands, one file for each noun. Written by operations and agent commands.
//!
//! Each noun module exports `pub const COMMANDS: &[crate::table::Command]` and is added to
//! [`GROUPS`] below. Dispatch (`main.rs`), `rendom help`, `rendom guide`, and completeness
//! tests all read the single table in `crate::table`.

use crate::table::Command;

/// Command groups registered from `commands/`. Add one entry per noun file.
pub const GROUPS: &[&[Command]] = &[];
