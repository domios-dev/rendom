//! All other commands, one file for each noun. Written by operations and agent commands.

use rendom_core::{Envelope, Error, Failure};

/// Takes the commands of this folder. None is there yet.
pub fn run(_words: &[String]) -> crate::Answer {
    None
}

/// The answer to words nobody takes.
pub fn unknown(words: &[String]) -> Envelope {
    let command = words.join(" ");
    let message = format!("no command \"{command}\"");
    let next = "see docs/AGENT_WORKFLOW.md, section 7";
    Envelope {
        command,
        result: Err(Error::new(
            Failure::Usage,
            "cli.unknown_command",
            message,
            next,
        )),
    }
}
