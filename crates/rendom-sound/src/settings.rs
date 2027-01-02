//! Tunable spatial-placement settings, backed by [`rendom_scene::SOUND_KNOBS`].

use rendom_core::{Error, Failure, Knob, Setting};
pub use rendom_scene::SOUND_KNOBS as KNOBS;
use rendom_scene::SoundSettings;

/// Sample rate shared with the film mixer.
pub(crate) const RATE: i64 = 48_000;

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
    pub voice_hold_db: f32,
    pub ray_spread_m: f32,
    pub room_smooth_ms: f32,
    pub room_damp_hz: f32,
    pub room_exit_near_m: f32,
    pub room_exit_far_m: f32,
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
            voice_hold_db: 3.0,
            ray_spread_m: 0.5,
            room_smooth_ms: 150.0,
            room_damp_hz: 3500.0,
            room_exit_near_m: 1.0,
            room_exit_far_m: 20.0,
        }
    }
}

impl Settings {
    /// All placement knobs, with ranges, units and defaults.
    pub fn knobs() -> &'static [Knob] {
        KNOBS
    }

    /// Resolve validated runtime settings from an optional authored scene `sound` block.
    pub fn from_scene(authored: Option<&SoundSettings>) -> Result<Self, Error> {
        let Some(authored) = authored else {
            return Ok(Self::default());
        };
        authored.validate()?;
        let mut out = Self::default();
        for knob in KNOBS {
            let name = knob.name.as_ref();
            if let Some(val) = authored.value(name) {
                out.set(name, val)?;
            }
        }
        out.validate()?;
        Ok(out)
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
            ("voice_hold_db", self.voice_hold_db),
            ("ray_spread_m", self.ray_spread_m),
            ("room_smooth_ms", self.room_smooth_ms),
            ("room_damp_hz", self.room_damp_hz),
            ("room_exit_near_m", self.room_exit_near_m),
            ("room_exit_far_m", self.room_exit_far_m),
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
            "voice_hold_db" => Some(self.voice_hold_db),
            "ray_spread_m" => Some(self.ray_spread_m),
            "room_smooth_ms" => Some(self.room_smooth_ms),
            "room_damp_hz" => Some(self.room_damp_hz),
            "room_exit_near_m" => Some(self.room_exit_near_m),
            "room_exit_far_m" => Some(self.room_exit_far_m),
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
            "voice_hold_db" => self.voice_hold_db = checked,
            "ray_spread_m" => self.ray_spread_m = checked,
            "room_smooth_ms" => self.room_smooth_ms = checked,
            "room_damp_hz" => self.room_damp_hz = checked,
            "room_exit_near_m" => self.room_exit_near_m = checked,
            "room_exit_far_m" => self.room_exit_far_m = checked,
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Validate all fields against their knob bounds and coupled invariants.
    pub fn validate(&self) -> Result<(), Error> {
        let mut checked = *self;
        for (name, value) in self.list() {
            checked.set(name, value)?;
        }
        if self.room_exit_far_m <= self.room_exit_near_m {
            return Err(Error::new(
                Failure::Refused,
                "sound.bad_setting",
                format!(
                    "room_exit_far_m ({}) must be greater than room_exit_near_m ({})",
                    self.room_exit_far_m, self.room_exit_near_m
                ),
                "set room_exit_far_m larger than room_exit_near_m",
            ));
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

    pub(crate) fn voice_hold_gain(&self) -> f32 {
        10.0_f32.powf(self.voice_hold_db / 20.0)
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
        assert_eq!(settings.get("voice_hold_db"), Some(3.0));
        assert_eq!(settings.get("ray_spread_m"), Some(0.5));
        assert_eq!(settings.get("room_exit_near_m"), Some(1.0));
        assert_eq!(settings.get("room_exit_far_m"), Some(20.0));
        settings.set("step_ms", 5.0).unwrap();
        assert_eq!(settings.get("step_ms"), Some(5.0));
        assert!(settings.set("step_ms", 500.0).is_err());
        assert!(settings.set("unknown_knob", 1.0).is_err());
        settings.validate().unwrap();
        settings.room_exit_far_m = 0.5;
        assert!(settings.validate().is_err());
    }
}
