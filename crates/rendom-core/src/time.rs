//! Film time in whole ticks, frames, and named strikes (`docs/AGENT_WORKFLOW.md`, section 8).

use crate::error::{Error, Failure};
use crate::name::Name;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One tick is one sound sample.
pub const TICKS_PER_SECOND: i64 = 48_000;

/// A moment of the film, or a span of time, in ticks. The film starts at 0.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Tick(pub i64);

impl Tick {
    /// The nearest tick to a number of seconds. Only for times typed by a person.
    pub fn from_seconds(seconds: f64) -> Self {
        Self((seconds * TICKS_PER_SECOND as f64).round() as i64)
    }

    /// Seconds, for people. Never calculate with it.
    pub fn seconds(self) -> f64 {
        self.0 as f64 / TICKS_PER_SECOND as f64
    }
}

impl std::ops::Add for Tick {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl std::ops::Sub for Tick {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }
}

/// Frames per second as a fraction: `[24, 1]`, `[24000, 1001]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "[u32; 2]", into = "[u32; 2]")]
pub struct FrameRate {
    frames: u32,
    seconds: u32,
}

impl FrameRate {
    /// `frames` in `seconds`. Zero in either is refused.
    pub fn new(frames: u32, seconds: u32) -> Result<Self, Error> {
        if frames == 0 || seconds == 0 {
            return Err(Error::new(
                Failure::Refused,
                "clock.bad_rate",
                format!("{frames}/{seconds} is not a frame rate"),
                "write it as a fraction of two whole numbers above zero: [24, 1]",
            ));
        }
        Ok(Self { frames, seconds })
    }

    /// Frames and seconds of the fraction.
    pub const fn parts(self) -> (u32, u32) {
        (self.frames, self.seconds)
    }

    /// The tick at which a frame begins, rounded **up** to a whole tick.
    pub fn frame_to_tick(self, frame: i64) -> Tick {
        let ticks = i128::from(frame) * i128::from(TICKS_PER_SECOND) * i128::from(self.seconds);
        let frames = i128::from(self.frames);
        Tick((-(-ticks).div_euclid(frames)) as i64)
    }

    /// The first frame that begins at or after a tick. An event belongs to this frame.
    pub fn tick_to_frame(self, tick: Tick) -> i64 {
        let below = (i128::from(tick.0) - 1) * i128::from(self.frames);
        let ticks = i128::from(TICKS_PER_SECOND) * i128::from(self.seconds);
        (below.div_euclid(ticks) + 1) as i64
    }
}

impl TryFrom<[u32; 2]> for FrameRate {
    type Error = Error;
    fn try_from([frames, seconds]: [u32; 2]) -> Result<Self, Error> {
        Self::new(frames, seconds)
    }
}

impl From<FrameRate> for [u32; 2] {
    fn from(rate: FrameRate) -> Self {
        [rate.frames, rate.seconds]
    }
}

/// Named moments. Here they are finished ticks; what a strike is bound to is known only to
/// `clock.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Strikes(pub BTreeMap<Name, Tick>);

impl Strikes {
    /// The tick of a strike.
    pub fn get(&self, name: &Name) -> Result<Tick, Error> {
        self.0.get(name).copied().ok_or_else(|| {
            let known: Vec<&str> = self.0.keys().map(Name::as_str).collect();
            Error::new(
                Failure::NotFound,
                "clock.unknown_strike",
                format!("no strike \"{name}\"; known: {}", known.join(", ")),
                "rendom clock show",
            )
        })
    }
}

/// All times of a film that do not belong to the scene.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilmTime {
    /// Frames per second.
    pub rate: FrameRate,
    /// The film runs from tick 0 up to, not including, this tick.
    pub end: Tick,
    /// The named moments.
    pub strikes: Strikes,
}

impl FilmTime {
    /// Reads a time file. A mistake in the text names file and line. The mark that some Windows
    /// editors put in front of a text does no harm.
    pub fn read(file: &str, text: &str) -> Result<Self, Error> {
        serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|error| {
            let code = match error.classify() {
                serde_json::error::Category::Data => "clock.invalid_value",
                _ => "clock.invalid_json",
            };
            Error::new(
                Failure::Refused,
                code,
                error.to_string(),
                "correct this line; the form: {\"rate\": [24, 1], \"end\": 240000, \"strikes\": {\"tower.hit\": 48000}}",
            )
            .at(file, error.line() as u32)
        })
    }
}

/// A time as it is written in a scene: `"tower.hit"`, `"tower.hit+0.2"`, `"tower.hit-1"`,
/// or plain seconds as a number.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Written", into = "Written")]
pub struct When {
    /// The strike it hangs on. `None`: the start of the film.
    pub strike: Option<Name>,
    /// Added to it.
    pub plus: Tick,
}

impl When {
    /// A plain moment.
    pub const fn tick(tick: Tick) -> Self {
        Self {
            strike: None,
            plus: tick,
        }
    }

    /// Reads the written form with a strike name.
    pub fn parse(text: &str) -> Result<Self, Error> {
        let bad = || {
            Error::new(
                Failure::Refused,
                "clock.bad_time",
                format!("\"{text}\" is not a time"),
                "write a strike with seconds added, \"tower.hit+0.2\", or plain seconds, 42.2",
            )
        };
        let cut = text.find(['+', '-']).unwrap_or(text.len());
        let (name, plus) = text.split_at(cut);
        let seconds = match plus {
            "" => 0.0,
            plus => plus.parse::<f64>().map_err(|_| bad())?,
        };
        if !seconds.is_finite() {
            return Err(bad());
        }
        Ok(Self {
            strike: Some(Name::new(name).map_err(|_| bad())?),
            plus: Tick::from_seconds(seconds),
        })
    }

    /// The finished tick. A moment that the card cannot count to, more than twelve hours before or
    /// after the start of the film, is refused.
    pub fn resolve(&self, strikes: &Strikes) -> Result<Tick, Error> {
        let start = match &self.strike {
            Some(name) => strikes.get(name)?,
            None => Tick(0),
        };
        let tick = start.0.checked_add(self.plus.0);
        let small = tick.filter(|tick| i32::try_from(*tick).is_ok());
        small.map(Tick).ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "clock.outside",
                format!("{self} is more than twelve hours from the start of the film"),
                "write an earlier time; rendom clock show lists the strikes",
            )
        })
    }
}

impl std::fmt::Display for When {
    /// As it is written in a scene.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match Written::from(self.clone()) {
            Written::Seconds(seconds) => write!(f, "{seconds}"),
            Written::Strike(text) => f.write_str(&text),
        }
    }
}

/// The two written forms of [`When`].
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Written {
    Seconds(f64),
    Strike(String),
}

impl TryFrom<Written> for When {
    type Error = Error;
    fn try_from(written: Written) -> Result<Self, Error> {
        match written {
            Written::Seconds(seconds) => Ok(Self::tick(Tick::from_seconds(seconds))),
            Written::Strike(text) => Self::parse(&text),
        }
    }
}

impl From<When> for Written {
    fn from(when: When) -> Self {
        match when.strike {
            None => Self::Seconds(when.plus.seconds()),
            Some(name) if when.plus == Tick(0) => Self::Strike(name.to_string()),
            Some(name) => Self::Strike(format!("{name}{:+}", when.plus.seconds())),
        }
    }
}

impl FrameRate {
    /// How long the shutter is open in a frame. `share` runs from 0 (no blur) to 1.
    pub fn shutter(self, frame: i64, share: f32) -> Tick {
        let frame_length = self.frame_to_tick(frame + 1) - self.frame_to_tick(frame);
        Tick((frame_length.0 as f64 * f64::from(share)).round() as i64)
    }
}

/// The moment of a sample of a picture. The shutter opens at `open`, the start of the frame;
/// sample 0 is that very moment, and all others lie before `open + length`.
///
/// The moment does not depend on the number of samples, so a draft uses the first samples of
/// the final. The spacing is the radical inverse in base 2.
pub fn sample_tick(open: Tick, length: Tick, sample: u32) -> Tick {
    Tick(open.0 + ((i128::from(length.0) * i128::from(sample.reverse_bits())) >> 32) as i64)
}
