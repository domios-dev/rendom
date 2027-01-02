# Sound in the film

Add WAV or FLAC recordings to the scene and mix them at 48 kHz stereo. The music bus drops by up to 8 dB when the voice bus is active.

## Example

From an empty folder, make three short signals to stand in for music, voice and an effect. FFmpeg must be on PATH.

```sh
rendom scene new --name sound_demo --by demo
rendom clock set end 2 --by demo
rendom clock set bell.hit --at 1.5 --by demo
ffmpeg -nostdin -loglevel error -f lavfi -i "sine=frequency=220:duration=2" bed.wav
ffmpeg -nostdin -loglevel error -f lavfi -i "sine=frequency=700:duration=0.4" voice.wav
ffmpeg -nostdin -loglevel error -f lavfi -i "sine=frequency=1200:duration=0.08" bell.wav
rendom scene sound add score bed.wav bus=music fade=0.1,0.2 --by demo
rendom scene sound add line voice.wav bus=voice from=0.7 --by demo
rendom scene sound add bell bell.wav from=bell.hit --by demo
rendom scene bus set music under=voice,-8 --by demo
rendom scene sound set score gain=-3 --by demo --dry-run
rendom scene sound list
rendom sound mix --out out/mix.wav
rendom sound check
```

```json expect
{"ok":true,"command":"sound check","data":{"warnings":[]}}
```

## Cue fields

- Use `from=SECONDS` or `from=STRIKE` for one start. Use `on=ACT.starts` or `on=ACT.ends` to play at each occurrence. Give several files separated by commas to vary repeated events.
- Use `gain=-6` for dB, `pan=-1` for left or `pan=1` for right, `looped=true` to repeat until the end, and `trim=IN,OUT` and `fade=IN,OUT` in seconds. Gain keys use `gain_keys=[{"at":0,"value":-6},{"at":1,"value":0}]` on the film clock.
- The built-in buses are `voice`, `effects`, `world` and `music`. Film cues default to `effects`. Put `into=BUS` on a bus to route it into another bus, and `under=BUS,DB` to duck it.
- `scene sound set NAME KEY=VALUE` changes the cue. `scene sound rm NAME --by NAME` removes it. Revisions and undo work like other scene edits.
- `sound check` reports starts, sounds past the film end and limiter use. It prints integrated loudness in LUFS and true peak in dBTP. A null reading indicates no measurable value.

## Listening to a finished mix

Use `rendom play --sound out/mix.wav`. Press Space to pause, use the arrows to scrub, and use I and O to set loop points. M mutes the window. `rendom play state` reports picture age, drops and audio gaps.

## Picture

Run `rendom guide sound --picture` to see the sound controls.
