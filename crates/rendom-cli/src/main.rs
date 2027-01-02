//! The command line of RENDOM.
//!
//! Every command is registered in `table.rs`. `still.rs` holds `rendom frame`, `guide.rs`
//! holds the built-in manual and help, and `commands/` holds operational commands
//! (`docs/ARCHITECTURE.md`, section 10).

mod commands;
mod guide;
mod guide_find;
mod letters;
mod load;
mod still;
mod surface;
mod table;

use rendom_core::Envelope;
use std::io::Write;
use table::{Action, Output};

/// What `still::run` answers: its envelope, or `None` if the words are not for it.
type Answer = Option<Envelope>;

fn dispatch(words: &[String]) -> Output {
    if words.is_empty() {
        return guide::overview(false);
    }
    if words.len() == 1 && words[0] == "--json" {
        return guide::overview(true);
    }
    if words.iter().any(|w| w == "--help" || w == "-h") {
        let mut json = false;
        let mut target = Vec::with_capacity(words.len());
        for word in words {
            if word == "--json" {
                json = true;
            } else if word != "--help" && word != "-h" {
                target.push(word.clone());
            }
        }
        if target.is_empty() {
            return guide::overview(json);
        }
        if let Some((cmd, _)) = table::find(&target) {
            return guide::command_help(cmd, json);
        }
        return guide::help_by_words(&target, json);
    }

    let Some((cmd, rest)) = table::find(words) else {
        return Output::Json(table::unknown(words));
    };
    match cmd.run {
        Action::Json(run) => Output::Json(run(rest)),
        Action::Stream(run) => Output::Streamed(run(rest)),
        Action::TextOrJson(run) => {
            let mut json = false;
            let mut filtered = Vec::with_capacity(rest.len());
            for word in rest {
                if word == "--json" {
                    json = true;
                } else {
                    filtered.push(word.clone());
                }
            }
            run(&filtered, json)
        }
    }
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let (text, exit) = match dispatch(&words) {
        Output::Json(envelope) => (format!("{}\n", envelope.to_json()), envelope.exit_code()),
        Output::Text { text, exit } => (text, exit),
        Output::Streamed(exit) => std::process::exit(exit),
    };
    print_and_exit(&text, exit);
}

fn print_and_exit(text: &str, exit: i32) -> ! {
    // Whoever reads may have had enough and closed the pipe (`| head`). The work is done all the
    // same, so the exit code stays that of the command.
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(text.as_bytes()).and_then(|()| out.flush());
    std::process::exit(exit);
}
