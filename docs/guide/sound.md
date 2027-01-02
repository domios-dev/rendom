# Sound in the film

Place WAV or FLAC cues, duck music under voice, and write a deterministic 48 kHz stereo mix. A mix can hold 512 MB of decoded samples and accepts source files up to 256 MB.

## Example

From an empty folder, make a scene and a short test tone. FFmpeg must be on PATH.

```sh gpu
rendom scene new --name sound_demo --by demo
rendom scene add keep class=tower size=[8,8,18] on=ground --by demo
ffmpeg -nostdin -loglevel error -f lavfi -i "sine=frequency=440:duration=2" -af "volume=0.15" tone.wav
rendom play --scene scene.json --sound tone.wav --samples 1 --seconds 1 --port 49746
```

```json expect
{"ok":true,"command":"play","data":{"quality":"fast","film_fps":24.0,"swapchain":true},"next":[]}
```

## Five values

- `scene sound add NAME FILE from=STRIKE` starts once. `on=ACT.ends` follows a performed event. Give comma-separated files to vary repeated events.
- Use `gain=-6`, `pan=-1`, `looped=true`, `trim=IN,OUT` and `fade=IN,OUT`. Gain keys follow the film clock. Use `scene sound set` or `rm` for revisioned edits.
- The buses are voice, effects, world and music. Use `scene bus set` with `into=BUS` to route or `under=BUS,DB` to duck.
- Use `rendom play --sound out/mix.wav`. Space pauses, arrows scrub, I and O loop, and M mutes.
- `rendom render fast --video out/film.mp4` and `rendom export clip --scene scene.json --dir out/fast` automatically include the scene mix.

From an empty folder, use a test tone for three cues.

```sh
rendom scene new --name sound_demo --by demo
rendom clock set end 2 --by demo
rendom clock set bell.hit --at 1.5 --by demo
ffmpeg -nostdin -loglevel error -f lavfi -i "sine=frequency=440:duration=2" tone.wav
rendom scene sound add score tone.wav bus=music fade=0.1,0.2 --by demo
rendom scene sound add line tone.wav bus=voice from=0.7 trim=0,0.4 --by demo
rendom scene sound add bell tone.wav from=bell.hit trim=0,0.08 --by demo
rendom sound mix --out out/mix.wav
rendom sound check
```

## Picture

Centred mono keeps its recorded level in both channels. Pan balances those channels. Run `rendom guide sound --picture` to see the controls.

## Usual mistake

- Keep cue paths relative to the scene and pass a strike with `from=`. For repeated performed events use `on=`.
