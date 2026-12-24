use rendom_core::{FrameRate, Name, Tick};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Schema identifier written into `clock.json`.
pub const CLOCK_SCHEMA: &str = "rendom.clock/1";

/// Default pre-roll before the first spoken word: 40 ms = 1,920 ticks at 48,000 Hz.
pub const DEFAULT_PREROLL_TICKS: i64 = 1_920;

/// One spoken word with start and end ticks relative to the line's first spoken word.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "(String, Tick, Tick)", into = "(String, Tick, Tick)")]
pub struct WordTiming {
    pub word: String,
    pub start: Tick,
    pub end: Tick,
}

impl WordTiming {
    pub fn new(word: impl Into<String>, start: Tick, end: Tick) -> Self {
        Self {
            word: word.into(),
            start,
            end,
        }
    }
}

impl From<(String, Tick, Tick)> for WordTiming {
    fn from((word, start, end): (String, Tick, Tick)) -> Self {
        Self { word, start, end }
    }
}

impl From<WordTiming> for (String, Tick, Tick) {
    fn from(w: WordTiming) -> Self {
        (w.word, w.start, w.end)
    }
}

/// One voice line in `clock.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClockLine {
    pub id: String,
    pub text: String,
    pub take: String,
    pub sha256: String,
    pub start: Tick,
    /// `[lead, tail]` relative to `start`: from the earlier of sound start and first word
    /// to the later of sound end and last letter.
    pub span: [Tick; 2],
    pub words: Vec<WordTiming>,
}

/// Which edge of the matched word phrase a bound strike attaches to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrikeEdge {
    #[default]
    Start,
    End,
}

fn is_default_edge(edge: &StrikeEdge) -> bool {
    *edge == StrikeEdge::Start
}

fn is_zero_tick(tick: &Tick) -> bool {
    tick.0 == 0
}

/// Stored strike definition in `clock.json`.
///
/// Bound strikes store **only** their word binding — never a computed tick, second, or frame —
/// so a bound strike can never become stale when a line moves or a new take is imported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StrikeBinding {
    /// Fixed at an explicit tick; never moves automatically, even with `--ripple`.
    Fixed { at: Tick },
    /// Bound to a word or phrase inside a spoken line.
    Bound {
        line: String,
        words: String,
        #[serde(default, skip_serializing_if = "is_default_edge")]
        edge: StrikeEdge,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        nth: Option<usize>,
        #[serde(default, skip_serializing_if = "is_zero_tick")]
        offset: Tick,
    },
}

/// Pinned approved audio mix (`docs/AGENT_WORKFLOW.md`, section 8).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MixPin {
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    pub sha256: String,
}

/// The film clock stored in `clock.json` beside the scene file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Clock {
    pub schema: String,
    pub fps: FrameRate,
    pub end: Tick,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix: Option<MixPin>,
    pub lines: Vec<ClockLine>,
    pub strikes: BTreeMap<Name, StrikeBinding>,
}

/// One resolved strike row returned by `Clock::show`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrikeRow {
    pub name: Name,
    pub tick: Tick,
    pub seconds: f64,
    pub frame: i64,
    pub bound: bool,
}

/// An overlap between two consecutive lines, or between the last line and `end`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Clash {
    pub line_id: String,
    /// Next line id, or `"end"` when running past the film end.
    pub into: String,
    pub overrun: Tick,
}

impl Clash {
    /// Overrun rounded to whole milliseconds (48 ticks = 1 ms at 48,000 Hz).
    pub fn overrun_ms(&self) -> i64 {
        (self.overrun.0 as f64 / 48.0).round() as i64
    }
}

/// Movement of one bound strike caused by a retake or line start change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrikeMovement {
    pub name: Name,
    pub old_tick: Tick,
    pub new_tick: Tick,
    pub old_frame: i64,
    pub new_frame: i64,
}

/// Shift of one voice line caused by `--ripple`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineShift {
    pub id: String,
    pub old_start: Tick,
    pub new_start: Tick,
}

/// A fixed strike whose position relative to neighbour lines or strikes changed after a retake.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixedStrikeNotice {
    pub name: Name,
    pub tick: Tick,
    pub frame: i64,
    pub note: String,
}

/// Options for `Clock::retake_*`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetakeOptions {
    pub ripple: bool,
}

/// Structured report returned by a successful retake.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetakeResult {
    pub line_id: String,
    pub take: String,
    pub rippled_by: Tick,
    pub moved_lines: Vec<LineShift>,
    pub bound_strikes: Vec<StrikeMovement>,
    pub fixed_strike_notices: Vec<FixedStrikeNotice>,
}
