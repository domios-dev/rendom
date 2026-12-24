//! The command line of RENDOM.
//!
//! Every command is registered in `table.rs`. `still.rs` holds `rendom frame`, `commands/`
//! holds operational commands (`docs/ARCHITECTURE.md`, section 10).

mod commands;
mod still;
mod table;

use rendom_core::Envelope;
use table::{Action, Output};

/// What `still::run` answers: its envelope, or `None` if the words are not for it.
type Answer = Option<Envelope>;

fn dispatch(words: &[String]) -> Output {
    let Some((cmd, rest)) = table::find(words) else {
        return Output::Json(table::unknown(words));
    };
    match cmd.run {
        Action::Json(run) => Output::Json(run(rest)),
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
    match dispatch(&words) {
        Output::Json(envelope) => {
            println!("{}", envelope.to_json());
            std::process::exit(envelope.exit_code());
        }
        Output::Text { text, exit } => {
            print!("{text}");
            std::process::exit(exit);
        }
    }
}
