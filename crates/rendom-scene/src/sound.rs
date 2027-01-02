//! Authored sound data. The mixer is owned by a separate crate.

use crate::Track;
use rendom_core::{Error, Failure, Knob, Name, Setting, Tick, When};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Named acoustic placement knobs shared by scene validation, CLI listing/editing, and the mixer.
pub const SOUND_KNOBS: &[Knob] = &[
    Knob::number("step_ms", "ms", [1.0, 50.0], 10.0, "how often sound distance and direction are sampled and smoothed between"),
    Knob::number("cut_smooth_ms", "ms", [1.0, 100.0], 20.0, "how long placed sounds take to settle on a new camera after a hard cut"),
    Knob::number("step_strength_power", "", [0.1, 3.0], 1.0, "how strongly an event's impact strength scales loudness; 1 is linear"),
    Knob::number("wall_step_ms", "ms", [10.0, 200.0], 50.0, "how often wall blocking rays are cast for audible sounds"),
    Knob::number("wall_gain_db", "dB", [-36.0, 0.0], -10.0, "loudness drop when a solid wall stands between sound and ear"),
    Knob::number("wall_cutoff_hz", "Hz", [150.0, 6000.0], 750.0, "low-pass cutoff when a solid wall blocks the sound"),
    Knob::number("far_cutoff_hz", "Hz", [1000.0, 20000.0], 4500.0, "gentle high-frequency air rolloff near far distance"),
    Knob::number("max_voices", "", [1.0, 256.0], 64.0, "maximum placed sounds mixed at once; softest beyond this are omitted"),
    Knob::number("voice_hold_db", "dB", [0.0, 12.0], 3.0, "loudness margin a newcomer must exceed to displace an active voice at the cap"),
    Knob::number("ray_spread_m", "m", [0.0, 2.0], 0.5, "diameter around a sound across which obstacle rays are sampled"),
    Knob::number("room_smooth_ms", "ms", [10.0, 1000.0], 150.0, "how long room reverberation takes to crossfade through a doorway"),
    Knob::number("room_damp_hz", "Hz", [500.0, 16000.0], 3500.0, "high-frequency damping inside reverberant rooms"),
    Knob::number("room_exit_near_m", "m", [0.1, 50.0], 1.0, "distance outside a room where its echo stays at full level"),
    Knob::number("room_exit_far_m", "m", [0.5, 200.0], 20.0, "distance outside a room where its echo fades to silence"),
];

/// Authored scene-level acoustic placement overrides. Omitted fields use [`SOUND_KNOBS`] defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoundSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_ms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_smooth_ms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_strength_power: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_step_ms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_gain_db: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_cutoff_hz: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub far_cutoff_hz: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_voices: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_hold_db: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ray_spread_m: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room_smooth_ms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room_damp_hz: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room_exit_near_m: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room_exit_far_m: Option<f32>,
}

impl SoundSettings {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn value(&self, name: &str) -> Option<f32> {
        let knob = SOUND_KNOBS.iter().find(|k| k.name == name)?;
        let raw = match name {
            "step_ms" => self.step_ms,
            "cut_smooth_ms" => self.cut_smooth_ms,
            "step_strength_power" => self.step_strength_power,
            "wall_step_ms" => self.wall_step_ms,
            "wall_gain_db" => self.wall_gain_db,
            "wall_cutoff_hz" => self.wall_cutoff_hz,
            "far_cutoff_hz" => self.far_cutoff_hz,
            "max_voices" => self.max_voices,
            "voice_hold_db" => self.voice_hold_db,
            "ray_spread_m" => self.ray_spread_m,
            "room_smooth_ms" => self.room_smooth_ms,
            "room_damp_hz" => self.room_damp_hz,
            "room_exit_near_m" => self.room_exit_near_m,
            "room_exit_far_m" => self.room_exit_far_m,
            _ => return None,
        };
        Some(raw.unwrap_or_else(|| match knob.default {
            Some(Setting::Number(v)) => v,
            _ => unreachable!("sound knobs are numeric"),
        }))
    }

    pub fn validate(&self) -> Result<(), Error> {
        for knob in SOUND_KNOBS {
            let val = self.value(knob.name.as_ref()).expect("known knob");
            knob.setting(Some(Setting::Number(val)))
                .map_err(|why| Error::new(Failure::Refused, "sound.bad_setting", why.message, "rendom scene sound settings"))?;
        }
        let near = self.value("room_exit_near_m").unwrap();
        let far = self.value("room_exit_far_m").unwrap();
        if far <= near {
            return Err(Error::new(
                Failure::Refused,
                "sound.bad_setting",
                format!("room_exit_far_m ({far}) must be greater than room_exit_near_m ({near})"),
                "rendom scene sound settings",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Sound {
    /// Name of the sound cue.
    pub name: Name,
    /// Relative sound files, chosen without repeating the last choice.
    pub files: Vec<String>,
    /// Destination bus. Defaults to world with a source object, effects otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bus: Option<Name>,
    /// Clock time or strike. Defaults to the start of the film.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<When>,
    /// Event name, for a sound that plays at each event instead of at a clock time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<Name>,
    /// Object that emits the sound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Name>,
    /// Share heard in the scene (1) versus directly on the film (0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_scene: Option<Track>,
    /// Gain in dB, default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain: Option<f32>,
    /// Gain over time in dB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain_keys: Option<Track>,
    /// Distance in metres up to which the sound is at full level, default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near: Option<f32>,
    /// Distance in metres at which the sound becomes inaudible, default 20.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub far: Option<f32>,
    /// Repeat the chosen file, default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub looped: Option<bool>,
    /// Start and end of the source excerpt in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trim: Option<[f32; 2]>,
    /// Fade in and fade out lengths in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade: Option<[f32; 2]>,
    /// Stereo position from -1 (left) to 1 (right), default centred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pan: Option<f32>,
}

impl<'de> Deserialize<'de> for Sound {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let sound = Sound::deserialize(deserializer)?;
        sound.start().map_err(serde::de::Error::custom)?;
        Ok(sound)
    }
}

impl Serialize for Sound {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Sound::serialize(self, serializer)
    }
}

impl Sound {
    /// Authored JSON line of each cue, in scene order.
    pub fn authored_lines(text: &str) -> Vec<u32> {
        let lines = crate::read::scan_json_lines(text);
        (0..)
            .map_while(|index| lines.get(&format!("/sounds/{index}")).copied())
            .collect()
    }

    /// The cue's start trigger, with the clock default filled in.
    pub fn start(&self) -> Result<SoundStart, Error> {
        match (&self.from, &self.on) {
            (Some(_), Some(_)) => Err(Error::new(
                Failure::Refused,
                "sound.two_starts",
                format!("sound {} has both from and on", self.name),
                "choose one start trigger",
            )),
            (_, Some(event)) => Ok(SoundStart::On(event.clone())),
            (from, None) => Ok(SoundStart::From(
                from.clone().unwrap_or(When::tick(Tick(0))),
            )),
        }
    }

    /// The bus and the default in-scene share. An `in_scene` track replaces that share.
    pub fn routing(&self) -> (&str, f32) {
        let (bus, share) = if self.at.is_some() {
            ("world", 1.0)
        } else {
            ("effects", 0.0)
        };
        (self.bus.as_ref().map_or(bus, Name::as_str), share)
    }

    /// Playback parameters with authored omissions filled in.
    pub fn filled(&self) -> Result<FilledSound<'_>, Error> {
        let (bus, in_scene) = self.routing();
        Ok(FilledSound {
            start: self.start()?,
            bus,
            in_scene,
            gain: self.gain.unwrap_or(0.0),
            near: self.near.unwrap_or(1.0),
            far: self.far.unwrap_or(20.0),
            looped: self.looped.unwrap_or(false),
            pan: self.pan.unwrap_or(0.0),
            trim: self.trim,
            fade: self.fade.unwrap_or_default(),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FilledSound<'a> {
    /// Clock or event trigger.
    pub start: SoundStart,
    /// Destination bus name.
    pub bus: &'a str,
    /// Default in-scene share from 0 to 1. An authored `in_scene` track can replace it.
    pub in_scene: f32,
    /// Gain in dB.
    pub gain: f32,
    /// Full-volume listening radius in metres.
    pub near: f32,
    /// Last audible distance in metres.
    pub far: f32,
    /// Whether the source file repeats.
    pub looped: bool,
    /// Stereo position from -1 to 1.
    pub pan: f32,
    /// Optional source excerpt in seconds.
    pub trim: Option<[f32; 2]>,
    /// Fade in and out lengths in seconds.
    pub fade: [f32; 2],
}

#[derive(Debug, Clone, PartialEq)]
pub enum SoundStart {
    /// Once at a clock time.
    From(When),
    /// Once for each occurrence of the event.
    On(Name),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bus {
    /// Name other cues and buses route into.
    pub name: Name,
    /// Parent bus. Omit to route into the film mix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub into: Option<Name>,
    /// Gain in dB, default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain: Option<f32>,
    /// Reduce gain while a different bus is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub under: Option<Under>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Under {
    /// Bus that controls the gain reduction.
    pub bus: Name,
    /// Gain in dB while that bus is active.
    pub gain: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Room {
    /// Name of the reverberant space.
    pub name: Name,
    /// Object that encloses the space.
    pub inside: Name,
    /// Reverberation decay in seconds.
    pub decay: f32,
    /// Share of reverberated sound, from 0 to 1.
    pub wet: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn sound_examples_keep_their_written_fields() {
        let examples = [
            json!({"name":"hum","files":["sound/hum.wav"],"bus":"world","at":"lamp","looped":true,"gain":-12.0,"far":12.0}),
            json!({"name":"steps","files":["sound/step_1.wav","sound/step_2.wav"],"bus":"effects","on":"hero.step","at":"hero"}),
            json!({"name":"theme","files":["sound/theme.flac"],"bus":"music","fade":[2.0,3.0]}),
        ];
        for example in examples {
            let sound: Sound = serde_json::from_value(example.clone()).unwrap();
            assert_eq!(serde_json::to_value(sound).unwrap(), example);
        }
        let both = json!({"name":"steps","files":["step.wav"],"from":0,"on":"hero.step"});
        let error = serde_json::from_value::<Sound>(both).unwrap_err();
        assert!(error.to_string().starts_with("sound.two_starts"));
        assert!(
            serde_json::from_value::<Sound>(json!({"name":"bad","files":[],"neer":1})).is_err()
        );

        let minimal = |at: Option<&str>| {
            serde_json::from_value::<Sound>(json!({
                "name":"cue","files":["cue.wav"],"at":at
            }))
            .unwrap()
        };
        assert_eq!(minimal(Some("lamp")).routing(), ("world", 1.0));
        assert_eq!(minimal(None).routing(), ("effects", 0.0));
        let cue = minimal(None);
        let defaults = cue.filled().unwrap();
        assert_eq!(
            (defaults.gain, defaults.near, defaults.far, defaults.pan),
            (0.0, 1.0, 20.0, 0.0)
        );
        assert_eq!(
            (defaults.looped, defaults.trim, defaults.fade),
            (false, None, [0.0; 2])
        );
        assert_eq!(defaults.start, SoundStart::From(When::tick(Tick(0))));
        assert_eq!(
            serde_json::to_value(minimal(None)).unwrap()["at"],
            Value::Null
        );
    }

    #[test]
    fn placed_sound_check_validates_object_and_listening_range() {
        let mut raw: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        let target = raw["objects"][0]["name"].clone();
        raw["sounds"] = json!([{
            "name": "hum", "files": ["hum.wav"], "at": target, "near": 1.0, "far": 12.0
        }]);
        assert!(crate::Scene::read("scene.json", &raw.to_string()).is_ok());

        raw["sounds"][0]["at"] = json!("no_such_lamp");
        let err = crate::Scene::read("scene.json", &raw.to_string()).unwrap_err();
        assert_eq!(err.code, "sound.no_place");

        raw["sounds"][0]["at"] = target.clone();
        raw["sounds"][0]["near"] = json!(15.0);
        let err = crate::Scene::read("scene.json", &raw.to_string()).unwrap_err();
        assert_eq!(err.code, "sound.bad_range");

        raw["sounds"] = json!([{
            "name": "hum", "files": ["hum.wav"], "far": 12.0
        }]);
        let err = crate::Scene::read("scene.json", &raw.to_string()).unwrap_err();
        assert_eq!(err.code, "sound.no_place");

        let solid_box = raw["objects"][2]["name"].clone();
        raw["sounds"] = json!([]);
        raw["rooms"] = json!([{
            "name": "hall", "inside": solid_box, "decay": 1.2, "wet": 0.35
        }]);
        assert!(crate::Scene::read("scene.json", &raw.to_string()).is_ok());

        raw["rooms"][0]["inside"] = json!("missing_room");
        assert_eq!(
            crate::Scene::read("scene.json", &raw.to_string()).unwrap_err().code,
            "sound.no_place"
        );
        raw["rooms"][0]["inside"] = solid_box.clone();
        raw["rooms"][0]["wet"] = json!(1.5);
        assert_eq!(
            crate::Scene::read("scene.json", &raw.to_string()).unwrap_err().code,
            "sound.bad_room"
        );

        raw["rooms"] = json!([]);
        raw["sounds"] = json!([{
            "name": "radio",
            "files": ["song.wav"],
            "at": target,
            "in_scene": [{"at": 0, "value": 1.0}, {"at": 2, "value": 0.0}]
        }]);
        assert!(crate::Scene::read("scene.json", &raw.to_string()).is_ok());

        raw["sounds"][0]["in_scene"][1]["value"] = json!(1.5);
        assert_eq!(
            crate::Scene::read("scene.json", &raw.to_string()).unwrap_err().code,
            "sound.bad_in_scene"
        );
        raw["sounds"] = json!([{
            "name": "radio",
            "files": ["song.wav"],
            "in_scene": [{"at": 0, "value": 1.0}]
        }]);
        assert_eq!(
            crate::Scene::read("scene.json", &raw.to_string()).unwrap_err().code,
            "sound.no_place"
        );
        // Plane and mesh rooms are refused: rooms require a solid box (hidden allowed).
        raw["sounds"] = json!([]);
        raw["rooms"] = json!([{
            "name": "hall", "inside": target, "decay": 1.2, "wet": 0.35
        }]);
        assert_eq!(
            crate::Scene::read("scene.json", &raw.to_string()).unwrap_err().code,
            "sound.room_open"
        );
        raw["objects"][2]["build"] = json!({"kind": "mesh", "file": "m.glb", "digest": "0".repeat(64)});
        raw["rooms"] = json!([{
            "name": "hall", "inside": solid_box, "decay": 1.2, "wet": 0.35
        }]);
        assert_eq!(
            crate::Scene::read("scene.json", &raw.to_string()).unwrap_err().code,
            "sound.room_open"
        );
        // Scene sound settings object validates bounds and room exit range.
        raw["rooms"] = json!([]);
        raw["objects"][2]["build"] = json!({"kind": "solid"});
        raw["sound"] = json!({"wall_gain_db": -18.0, "voice_hold_db": 4.0, "ray_spread_m": 0.4, "room_exit_near_m": 2.0, "room_exit_far_m": 15.0});
        assert!(crate::Scene::read("scene.json", &raw.to_string()).is_ok());
        raw["sound"] = json!({"room_exit_near_m": 10.0, "room_exit_far_m": 5.0});
        assert_eq!(
            crate::Scene::read("scene.json", &raw.to_string()).unwrap_err().code,
            "sound.bad_setting"
        );
        raw["sound"] = json!({"wall_gain_db": 10.0});
        assert_eq!(
            crate::Scene::read("scene.json", &raw.to_string()).unwrap_err().code,
            "sound.bad_setting"
        );
    }
}
