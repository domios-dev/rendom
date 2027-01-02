//! Tunable spatial-placement settings, backed by [`rendom_core::Knob`].

use rendom_core::{Error, Failure, Knob, Setting};

/// Sample rate shared with the film mixer.
pub(crate) const RATE: i64 = 48_000;

/// Hysteresis margin (dB) a newcomer must exceed to displace an already-kept voice at the cap.
pub(crate) const VOICE_HOLD_DB: f32 = 3.0;

/// Named knobs controlling spatial placement so tools and agents can list, set and read them back.
pub const KNOBS: &[Knob] = &[
    Knob::number(
        "step_ms",
        "ms",
        [1.0, 50.0],
        10.0,
        "how often sound distance and direction are sampled and smoothed between",
    ),
    Knob::number(
        "cut_smooth_ms",
        "ms",
        [1.0, 100.0],
        20.0,
        "how long placed sounds take to settle on a new camera after a hard cut",
    ),
    Knob::number(
        "step_strength_power",
        "",
        [0.1, 3.0],
        1.0,
        "how strongly an event's impact strength scales loudness; 1 is linear",
    ),
    Knob::number(
        "wall_step_ms",
        "ms",
        [10.0, 200.0],
        50.0,
        "how often wall blocking rays are cast for audible sounds",
    ),
    Knob::number(
        "wall_gain_db",
        "dB",
        [-36.0, 0.0],
        -10.0,
        "loudness drop when a solid wall stands between sound and ear",
    ),
    Knob::number(
        "wall_cutoff_hz",
        "Hz",
        [150.0, 6000.0],
        750.0,
        "low-pass cutoff when a solid wall blocks the sound",
    ),
    Knob::number(
        "far_cutoff_hz",
        "Hz",
        [1000.0, 20000.0],
        4500.0,
        "gentle high-frequency air rolloff near far distance",
    ),
    Knob::number(
        "max_voices",
        "",
        [1.0, 256.0],
        64.0,
        "maximum placed sounds mixed at once; softest beyond this are omitted",
    ),
    Knob::number(
        "room_smooth_ms",
        "ms",
        [10.0, 1000.0],
        150.0,
        "how long room reverberation takes to crossfade through a doorway",
    ),
    Knob::number(
        "room_damp_hz",
        "Hz",
        [500.0, 16000.0],
        3500.0,
        "high-frequency damping inside reverberant rooms",
    ),
];

/// Tunable acoustic placement settings, all backed by [`KNOBS`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub step_ms: f32,
    pub cut_smooth_ms: f32,
    pub step_strength_power: f32,
    pub wall_step_ms: f32,
    pub wall_gain_db: f32,
    pub wall_cutoff_hz: f32,
    pub far_cutoff_hz: f32,
    pub max_voices: f32,
    pub room_smooth_ms: f32,
    pub room_damp_hz: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            step_ms: 10.0,
            cut_smooth_ms: 20.0,
            step_strength_power: 1.0,
            wall_step_ms: 50.0,
            wall_gain_db: -10.0,
            wall_cutoff_hz: 750.0,
            far_cutoff_hz: 4500.0,
            max_voices: 64.0,
            room_smooth_ms: 150.0,
            room_damp_hz: 3500.0,
        }
    }
}

impl Settings {
    /// All placement knobs, with ranges, units and defaults.
    pub fn knobs() -> &'static [Knob] {
        KNOBS
    }

    /// List every setting name with its current value.
    pub fn list(&self) -> Vec<(&'static str, f32)> {
        vec![
            ("step_ms", self.step_ms),
            ("cut_smooth_ms", self.cut_smooth_ms),
            ("step_strength_power", self.step_strength_power),
            ("wall_step_ms", self.wall_step_ms),
            ("wall_gain_db", self.wall_gain_db),
            ("wall_cutoff_hz", self.wall_cutoff_hz),
            ("far_cutoff_hz", self.far_cutoff_hz),
            ("max_voices", self.max_voices),
            ("room_smooth_ms", self.room_smooth_ms),
            ("room_damp_hz", self.room_damp_hz),
        ]
    }

    /// Read a setting back by name.
    pub fn get(&self, name: &str) -> Option<f32> {
        match name {
            "step_ms" => Some(self.step_ms),
            "cut_smooth_ms" => Some(self.cut_smooth_ms),
            "step_strength_power" => Some(self.step_strength_power),
            "wall_step_ms" => Some(self.wall_step_ms),
            "wall_gain_db" => Some(self.wall_gain_db),
            "wall_cutoff_hz" => Some(self.wall_cutoff_hz),
            "far_cutoff_hz" => Some(self.far_cutoff_hz),
            "max_voices" => Some(self.max_voices),
            "room_smooth_ms" => Some(self.room_smooth_ms),
            "room_damp_hz" => Some(self.room_damp_hz),
            _ => None,
        }
    }

    /// Validate and set one setting by name.
    pub fn set(&mut self, name: &str, value: f32) -> Result<(), Error> {
        let knob = KNOBS
            .iter()
            .find(|knob| knob.name == name)
            .ok_or_else(|| {
                let known: Vec<_> = KNOBS.iter().map(|k| k.name.as_ref()).collect();
                Error::new(
                    Failure::NotFound,
                    "sound.unknown_setting",
                    format!("no sound setting \"{name}\"; known: {}", known.join(", ")),
                    "use one of the listed sound settings",
                )
            })?;
        let Setting::Number(checked) = knob.setting(Some(Setting::Number(value)))? else {
            unreachable!("placement knobs are numeric");
        };
        match name {
            "step_ms" => self.step_ms = checked,
            "cut_smooth_ms" => self.cut_smooth_ms = checked,
            "step_strength_power" => self.step_strength_power = checked,
            "wall_step_ms" => self.wall_step_ms = checked,
            "wall_gain_db" => self.wall_gain_db = checked,
            "wall_cutoff_hz" => self.wall_cutoff_hz = checked,
            "far_cutoff_hz" => self.far_cutoff_hz = checked,
            "max_voices" => self.max_voices = checked,
            "room_smooth_ms" => self.room_smooth_ms = checked,
            "room_damp_hz" => self.room_damp_hz = checked,
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Validate all fields against their knob bounds.
    pub fn validate(&self) -> Result<(), Error> {
        let mut checked = *self;
        for (name, value) in self.list() {
            checked.set(name, value)?;
        }
        Ok(())
    }

    pub(crate) fn step_ticks(&self) -> i64 {
        ((f64::from(self.step_ms) * RATE as f64 / 1000.0).round() as i64).max(1)
    }

    pub(crate) fn cut_smooth_ticks(&self) -> i64 {
        ((f64::from(self.cut_smooth_ms) * RATE as f64 / 1000.0).round() as i64).max(1)
    }

    pub(crate) fn wall_step_ticks(&self) -> i64 {
        ((f64::from(self.wall_step_ms) * RATE as f64 / 1000.0).round() as i64).max(1)
    }

    pub(crate) fn max_voices_count(&self) -> usize {
        (self.max_voices.round() as usize).max(1)
    }

    pub(crate) fn room_slew_per_sample(&self) -> f32 {
        let samples = (f64::from(self.room_smooth_ms) * RATE as f64 / 1000.0).max(1.0);
        (1.0 / samples) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_list_get_set_and_validate_through_knobs() {
        let mut settings = Settings::default();
        assert_eq!(Settings::knobs().len(), settings.list().len());
        assert_eq!(settings.get("wall_gain_db"), Some(-10.0));
        assert_eq!(settings.get("wall_cutoff_hz"), Some(750.0));
        settings.set("step_ms", 5.0).unwrap();
        assert_eq!(settings.get("step_ms"), Some(5.0));
        assert!(settings.set("step_ms", 500.0).is_err());
        assert!(settings.set("unknown_knob", 1.0).is_err());
        settings.validate().unwrap();
    }
}
