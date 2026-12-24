//! Moves a finished file onto its final name.
//!
//! On Windows a virus scanner, a player or a search index holds a file for a moment, and the
//! rename fails although nothing is wrong. All crates that write files use this one rule.

use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

/// How long [`replace`] tries before it gives up.
pub const PATIENCE: Duration = Duration::from_secs(2);

/// Moves `from` onto `to`, over an old file of that name, and keeps trying for [`PATIENCE`]
/// while another program holds one of the two.
///
/// After an error `from` is still there. Whether it is thrown away or kept is the caller's
/// decision: a finished film is not deleted because its old version is open in a player.
pub fn replace(from: &Path, to: &Path) -> io::Result<()> {
    replace_within(from, to, PATIENCE)
}

/// As [`replace`], with its own limit. The last try happens at the limit, not before it.
pub fn replace_within(from: &Path, to: &Path, patience: Duration) -> io::Result<()> {
    let end = Instant::now() + patience;
    let mut pause = Duration::from_millis(1);
    loop {
        let last = Instant::now() >= end;
        match std::fs::rename(from, to) {
            Err(error) if !last && is_held(&error) && !to.is_dir() => {
                std::thread::sleep(pause.min(end.saturating_duration_since(Instant::now())));
                pause = (pause * 2).min(Duration::from_millis(50));
            }
            done => return done,
        }
    }
}

/// Whether the error says that another program holds the file. Windows answers 5 (access denied)
/// if the target is held, 32 or 33 (sharing, lock) if the new file is.
fn is_held(error: &io::Error) -> bool {
    cfg!(windows) && matches!(error.raw_os_error(), Some(5 | 32 | 33))
}
