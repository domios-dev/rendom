//! The film clock: lines, words, strikes, retakes, and SRT subtitles
//! (`docs/AGENT_WORKFLOW.md`, section 8).
//!
//! `clock.json` stores only bindings for word-bound strikes — never their computed times —
//! so a new voice take automatically moves every strike bound to its words.
//! Uses `Tick`, `FrameRate`, `Strikes`, `FilmTime`, `Name`, and `Error` from `rendom-core`.

mod clock;
mod lock;
mod model;
mod voice;

pub use clock::ClockStore;
pub use lock::DEFAULT_LOCK_TIMEOUT;

pub use model::{
    CLOCK_SCHEMA, Clash, Clock, ClockLine, DEFAULT_PREROLL_TICKS, FixedStrikeNotice, LineShift,
    MixPin, RetakeOptions, RetakeResult, StrikeBinding, StrikeEdge, StrikeMovement, StrikeRow,
    WordTiming,
};
pub use voice::{
    ExtractedTakeWords, LineSpec, audio_duration_samples_48k, compute_span,
    extract_words_from_char_alignment, hash_matches, hash_single_file, hash_take_files,
    parse_lines_json, parse_words_file, resolve_take_files,
};
