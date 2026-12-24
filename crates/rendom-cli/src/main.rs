//! The command line of RENDOM: one JSON envelope on standard output, nothing else there.
//!
//! No command exists yet. `still.rs` belongs to the first frame, `commands/` to operations, so
//! that the two never meet in a file (`docs/ARCHITECTURE.md`, section 10).

mod commands;
mod still;

use rendom_core::Envelope;

/// What a command file answers: its envelope, or `None` if the words are not for it.
type Answer = Option<Envelope>;

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let envelope = still::run(&words)
        .or_else(|| commands::run(&words))
        .unwrap_or_else(|| commands::unknown(&words));
    println!("{}", envelope.to_json());
    std::process::exit(envelope.exit_code());
}
