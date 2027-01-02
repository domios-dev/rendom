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

- `scene sound add NAME FILE from=STRIKE` starts once; `on=HERO.step` follows footfalls by place and strength. Comma-separated files vary without consecutive repeats.
- Place cues with `at=OBJECT`, `near=1`, `far=20`. Walls dull and soften sound; `world` fades smoothly between object (1) and film (0).
- Add reverberation with `scene room set NAME inside=OBJECT decay=1.2 wet=0.35`. Rooms answer for emitters and listener, changing smoothly across doors.
- Buses are voice, effects, world and music (`world` when placed). Use `scene bus set` with `into=BUS` or `under=BUS,DB` to duck.
- `rendom render fast --video out/film.mp4` and `rendom export clip --scene scene.json --dir out/fast` automatically include the scene mix.

From an empty folder, mix film cues and a placed hum.

```sh
rendom scene new --name sound_demo --by demo
rendom scene add lamp class=block size=[0.4,0.4,1.2] on=ground --by demo
rendom clock set end 2 --by demo
ffmpeg -nostdin -loglevel error -f lavfi -i "sine=frequency=440:duration=2" tone.wav
rendom scene sound add score tone.wav bus=music fade=0.1,0.2 --by demo
rendom scene sound add line tone.wav bus=voice from=0.7 trim=0,0.4 --by demo
rendom scene sound add hum tone.wav at=lamp near=1 far=12 gain=-6 looped=true --by demo
rendom sound mix --out out/mix.wav
rendom sound check
```

## Picture

Centred mono keeps its recorded level in both channels. Pan balances those channels. Run `rendom guide sound --picture` to see the controls.

## Usual mistake

- Keep cue paths relative to the scene and pass a strike with `from=`. For repeated performed events use `on=`.
